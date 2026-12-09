"""loupgym.active: frames, protocols, the label store and the labellers (no GPU, no LoupDFT)."""
from __future__ import annotations

import json
import sys
import textwrap

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from loupgym.active.frames import (Prediction, atom_errors, force_rmse, frame_hash, frame_id, reference, tag,
                                   with_labels)
from loupgym.active.labellers import FunctionLabeller, ReplayLabeller
from loupgym.active.labellers import loupdft as ldft
from loupgym.active.protocol import Acceptance, Protocol, check_label
from loupgym.active.store import LabelRecord, LabelStore


def _cell(seed=0, n=2):
    a = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((n, n, n))
    a.positions += np.random.default_rng(seed).normal(0.0, 0.03, a.positions.shape)
    return a


def _pred(a, scale=0.1, seed=0):
    f = np.random.default_rng(seed).normal(0.0, scale, (len(a), 3))
    f -= f.mean(axis=0)
    return Prediction(-3.5 * len(a), f, np.eye(3) * 1e-3)


# ---------------------------------------------------------------- frames
def test_frame_hash_ignores_signed_zero_and_sub_micro_moves_but_not_real_moves():
    a = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], cell=np.eye(3) * 4, pbc=True)
    b = a.copy()
    b.positions[0, 0] = -0.0
    assert frame_hash(a) == frame_hash(b)
    b.positions[1, 2] += 2e-7
    assert frame_hash(a) == frame_hash(b)
    b.positions[1, 2] += 1e-5
    assert frame_hash(a) != frame_hash(b)
    c = a.copy()
    c.pbc = [True, True, False]
    assert frame_hash(a) != frame_hash(c)


def test_tag_sets_the_sampling_tags_and_refuses_unknown_strata():
    a = tag(_cell(), trajectory_id="t0", stratum="margin", condition="T600", time=3)
    assert a.info["frame_id"] == frame_hash(a) == frame_id(a)
    assert (a.info["trajectory_id"], a.info["stratum"], a.info["condition"], a.info["time"]) == ("t0", "margin",
                                                                                                  "T600", 3)
    with pytest.raises(ValueError):
        tag(_cell(), trajectory_id="t0", stratum="surface")


def test_labels_and_per_atom_errors_use_the_component_convention():
    a = _cell()
    p = _pred(a)
    b = with_labels(a, p, weight=0.5)
    r = reference(b)
    assert r.energy == p.energy and np.allclose(r.forces, p.forces) and np.allclose(r.stress, p.stress)
    assert b.info["distill_weight"] == 0.5 and a.info.get("REF_energy") is None
    q = Prediction(p.energy, p.forces + 0.01)
    e = atom_errors(q, p)
    assert np.allclose(e, 0.01)                 # |(0.01, 0.01, 0.01)| / sqrt(3)
    assert force_rmse([e]) == pytest.approx(0.01)
    mol = a.copy()
    mol.pbc = False
    assert "REF_stress" not in with_labels(mol, p).info


# ---------------------------------------------------------------- protocol
def test_protocol_hash_follows_physics_and_pseudo_files_not_paths_or_names(tmp_path):
    for el in ("Cu", "Ni"):
        (tmp_path / f"{el}.upf").write_text(f"pseudo {el}")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "Cu.upf").write_text("pseudo Cu")
    base = Protocol(code="loupdft", xc="pbe", pseudopotentials=(("Cu", str(tmp_path / "Cu.upf")),), ecut_ev=500.0,
                    kspacing=0.25, smearing=("fermi-dirac", 0.1), name="a")
    with pytest.raises(ValueError):
        base.hash()                              # pseudo files not hashed yet
    h = base.with_pseudo_hashes().hash()
    moved = Protocol(**{**base.__dict__, "pseudopotentials": (("Cu", str(tmp_path / "other" / "Cu.upf")),),
                        "name": "b"}).with_pseudo_hashes()
    assert moved.hash() == h
    assert Protocol(**{**base.__dict__, "ecut_ev": 520.0}).with_pseudo_hashes().hash() != h
    (tmp_path / "other" / "Cu.upf").write_text("pseudo Cu, other version")
    changed = Protocol(**{**base.__dict__, "pseudopotentials": (("Cu", str(tmp_path / "other" / "Cu.upf")),)})
    assert changed.with_pseudo_hashes().hash() != h
    rt = Protocol.from_dict(json.loads(json.dumps(base.with_pseudo_hashes().to_dict())))
    assert rt.hash() == h
    assert Protocol(code="replay").hash() == Protocol(code="replay", name="x").hash()


def test_a_k_point_shift_enters_the_hash_and_reaches_the_worker_s_calculator(monkeypatch):
    import sys
    import types

    from loupgym.active.labellers import loupdft_worker as w

    base = Protocol(code="loupdft", xc="pbe", ecut_ev=1142.9, kpts=(1, 1, 1))
    shifted = Protocol(**{**base.__dict__, "kshift": (1, 1, 1)})
    assert "kshift" not in base.hashed_fields()          # no shift: hashes written before the field still hold
    assert Protocol(**{**base.__dict__, "kshift": (0, 0, 0)}).hash() == base.hash()
    assert shifted.hash() != base.hash()
    assert Protocol.from_dict(json.loads(json.dumps(shifted.to_dict()))).kshift == (1, 1, 1)
    with pytest.raises(ValueError):
        Protocol(**{**base.__dict__, "kshift": (2, 0, 0)})
    made = []
    fake = types.ModuleType("loupdft.calculator")
    fake.LoupDFT = lambda **kw: made.append(kw) or kw
    monkeypatch.setitem(sys.modules, "loupdft", types.ModuleType("loupdft"))
    monkeypatch.setitem(sys.modules, "loupdft.calculator", fake)
    w._calculator(shifted.to_dict(), np.eye(3) * 11.7, 0, {"Sr": "Sr.upf"})
    w._calculator(base.to_dict(), np.eye(3) * 11.7, 0, {"Sr": "Sr.upf"})
    assert made[0]["kshift"] == (1, 1, 1) and made[0]["kpts"] == (1, 1, 1)
    assert "kshift" not in made[1]
    # a machine's engine setting reaches the engine and leaves the protocol alone; physics stays the protocol's
    engine = w.engine_options(["arena_mb=39000", "fft_batch=4"])
    assert engine == {"arena_mb": 39000, "fft_batch": 4}
    with_scf = Protocol(**{**shifted.__dict__, "scf": (("scf_etol", 1e-8),)})
    w._calculator(with_scf.to_dict(), np.eye(3) * 11.7, 1, {"Sr": "Sr.upf"}, engine)
    assert made[2]["scf"] == {"scf_etol": 1e-8, "arena_mb": 39000, "fft_batch": 4, "scf_max_iter": 200}
    with pytest.raises(SystemExit):
        w._calculator(with_scf.to_dict(), np.eye(3) * 11.7, 0, {"Sr": "Sr.upf"}, {"scf_etol": 1e-4})
    with pytest.raises(SystemExit):
        w.engine_options(["arena_mb"])


def test_check_label_names_each_failed_acceptance_check():
    acc = Acceptance()
    f = np.zeros((4, 3))
    assert check_label(-10.0, f, 4, {"converged": True}, acc) == []
    assert "SCF not converged" in check_label(-10.0, f, 4, {"converged": False}, acc)
    assert any("top band" in w for w in check_label(-10.0, f, 4, {"top_occupation": 0.01}, acc))
    g = f.copy()
    g[0] = [0.1, 0.0, 0.0]
    assert any("net force" in w for w in check_label(-10.0, g, 4, {}, acc))
    h = f.copy()
    h[0], h[1] = [60.0, 0.0, 0.0], [-60.0, 0.0, 0.0]
    assert any("ceiling" in w or "50" in w for w in check_label(-10.0, h, 4, {}, acc))
    assert check_label(-10.0, f, 4, {}, acc, stratum_median_ev_atom=-2.4) == []
    assert any("window" in w or "median" in w for w in check_label(-10.0, f, 4, {}, acc, stratum_median_ev_atom=-4.0))
    assert check_label(float("nan"), f, 4, {}, acc)


# ---------------------------------------------------------------- store
def test_store_is_append_only_keyed_by_frame_and_protocol_and_survives_a_torn_line(tmp_path):
    a, b = tag(_cell(0), trajectory_id="t"), tag(_cell(1), trajectory_id="t", time=1)
    r1 = LabelRecord.from_atoms(a, "p1", "ok", **_pred(a).__dict__, details={"converged": True},
                                provenance={"round": 1})
    r2 = LabelRecord.from_atoms(b, "p1", "failed", details={"errors": ["x", "y"]})
    store = LabelStore(tmp_path / "s")
    assert store.add(r1) and store.add(r2)
    assert not store.add(r1)                     # same frame, same protocol: refused
    r3 = LabelRecord.from_atoms(a, "p2", "ok", **_pred(a, seed=3).__dict__)
    assert store.add(r3)                         # same frame, other protocol
    with open(tmp_path / "s" / "records.jsonl", "a") as fh:
        fh.write('{"frame_id": "half a line')
    again = LabelStore(tmp_path / "s")
    assert len(again) == 3 and again.torn_lines == 1
    assert [r.frame_id for r in again.records("p1")] == [frame_id(a)]
    assert len(list(again.records("p1", status=None))) == 2
    fr = again.frames("p1")
    assert len(fr) == 1 and np.allclose(reference(fr[0]).forces, _pred(a).forces)
    assert again.get(frame_id(b), "p1").status == "failed"
    assert again.summary() == {"p1": {"ok": 1, "failed": 1, "rejected": 0}, "p2": {"ok": 1, "failed": 0, "rejected": 0}}
    c = tag(_cell(2), trajectory_id="t", time=2)
    assert again.add(LabelRecord.from_atoms(c, "p1", "ok", **_pred(c).__dict__))   # after the torn line
    third = LabelStore(tmp_path / "s")
    assert len(third) == 4 and third.torn_lines == 1 and third.get(frame_id(c), "p1").ok


def test_records_keep_d3_apart_and_can_give_labels_without_it(tmp_path):
    a = tag(_cell(), trajectory_id="t")
    p = _pred(a)
    fd3 = np.full((len(a), 3), 0.01)
    rec = LabelRecord.from_atoms(a, "p", "ok", energy=p.energy, forces=p.forces, stress=p.stress, energy_d3=-1.0,
                                 forces_d3=fd3, stress_d3=np.eye(3) * 1e-4)
    back = LabelRecord.from_json(rec.to_json())
    assert back.prediction().energy == pytest.approx(p.energy)
    assert back.prediction(without_d3=True).energy == pytest.approx(p.energy + 1.0)
    assert np.allclose(back.prediction(without_d3=True).forces, p.forces - fd3)
    assert np.allclose(reference(back.to_atoms(without_d3=True)).forces, p.forces - fd3)


def test_records_of_frames_read_back_from_extxyz_store_their_numpy_tags(tmp_path):
    # the LoupDFT proof of 30 Nov 2026: extxyz gives "time" back as int64, and json.dumps refused the record;
    # and an empty condition ("condition= time=7") was read back as the condition "time=7", without a time
    from ase.io import read, write
    write(tmp_path / "f.extxyz", [tag(_cell(), trajectory_id="t", time=7),
                                  tag(_cell(1), trajectory_id="t", condition="T300", time=8)])
    b = read(tmp_path / "f.extxyz", 1)
    assert (b.info["condition"], b.info["time"]) == ("T300", 8)
    a = read(tmp_path / "f.extxyz", 0)
    assert "condition" not in a.info and isinstance(a.info["time"], np.integer) and a.info["time"] == 7
    details = {"iterations": np.int64(13), "converged": np.bool_(True), "gap": np.float32(0.5),
               "eig": np.array([1.0, 2.0]), "nested": {"k": (np.int32(2), 3)}}
    rec = LabelRecord.from_atoms(a, "p", "ok", **_pred(a).__dict__, details=details)
    store = LabelStore(tmp_path / "s")
    assert store.add(rec)
    back = LabelStore(tmp_path / "s").get(frame_id(a), "p")
    assert back.provenance["time"] == 7 and back.to_atoms().info["time"] == 7
    assert back.details == {"iterations": 13, "converged": True, "gap": 0.5, "eig": [1.0, 2.0],
                            "nested": {"k": [2, 3]}}
    # a tagged frame keeps its identity when its positions hash differently after a file round trip
    c = _cell(2)
    c.positions[0, 0] = 1.0000004
    tag(c, trajectory_id="t", time=9)
    c.positions[0, 0] = 1.0000006               # as if read back on the other side of the 1e-6 A grid's boundary
    assert frame_hash(c) != c.info["frame_id"]
    rc = LabelRecord.from_atoms(c, "p", "ok", **_pred(c).__dict__)
    assert rc.frame_id == c.info["frame_id"] == frame_id(c)
    assert store.add(rc) and LabelStore(tmp_path / "s").get(frame_id(c), "p") is not None


# ---------------------------------------------------------------- labellers
def test_function_labeller_retries_once_then_sets_a_frame_aside_and_rejects_bad_labels():
    frames = [tag(_cell(s), trajectory_id="t", time=s) for s in range(4)]
    calls = {}

    def fn(atoms, attempt):
        k = atoms.info["time"]
        calls[k] = calls.get(k, 0) + 1
        if k == 1 and attempt == 0:
            raise RuntimeError("SCF did not converge")
        if k == 2:
            raise RuntimeError("SCF did not converge")
        p = _pred(atoms, seed=k)
        if k == 3:
            p = Prediction(p.energy, p.forces + 1.0)     # net force: rejected
        return p, {"iterations": 12}

    lab = FunctionLabeller(Protocol(code="analytic"), fn)
    recs = lab.label(frames, provenance={"round": 2})
    assert [r.status for r in recs] == ["ok", "ok", "failed", "rejected"]
    assert calls == {0: 1, 1: 2, 2: 2, 3: 1}
    assert recs[1].details["tries"] == 2 and len(recs[2].details["errors"]) == 2
    assert recs[0].details["iterations"] == 12 and recs[0].provenance["round"] == 2
    assert recs[0].provenance["protocol_hash"] == lab.protocol_hash
    assert any("net force" in w for w in recs[3].details["rejected"])
    assert lab.counts["ok"] == 2 and lab.counts["failed"] == 1 and lab.counts["rejected"] == 1


def test_replay_labeller_reveals_stored_labels_and_fails_unknown_frames():
    frames = [tag(_cell(s), trajectory_id="t", time=s) for s in range(3)]
    labelled = [with_labels(a, _pred(a, seed=i)) for i, a in enumerate(frames[:2])]
    lab = ReplayLabeller.from_frames(Protocol(code="replay"), labelled)
    recs = lab.label(frames)
    assert [r.status for r in recs] == ["ok", "ok", "failed"]
    assert np.allclose(recs[1].prediction().forces, _pred(frames[1], seed=1).forces)
    assert lab.revealed == [frame_hash(a) for a in frames]


def _ldft_protocol(tmp_path):
    (tmp_path / "Cu.upf").write_text("pseudo")
    return Protocol(code="loupdft", xc="pbe", pseudopotentials=(("Cu", str(tmp_path / "Cu.upf")),), ecut_ev=400.0,
                    kpts=(1, 1, 1))


def test_loupdft_jobs_go_by_trajectory_in_time_order_and_results_come_back_in_frame_order(tmp_path):
    frames = [tag(_cell(s), trajectory_id=t, time=k) for s, (t, k) in
              enumerate([("b", 2), ("a", 1), ("b", 0), ("a", 0), ("b", 1)])]
    assert ldft.ordered_for_restarts(frames) == [2, 4, 0, 3, 1]
    lab = ldft.LoupDFTLabeller(_ldft_protocol(tmp_path), tmp_path / "w", run_job=False)
    assert lab.label(frames) == []
    job = lab.jobs[-1]
    rows = json.loads((job / "job.json").read_text())["frames"]
    assert [(r["trajectory_id"], r["time"]) for r in rows] == [("b", 0), ("b", 1), ("b", 2), ("a", 0), ("a", 1)]
    lines = []
    for i, a in enumerate(frames[:3]):
        p = _pred(a, seed=i)
        lines.append(json.dumps({"frame_id": frame_hash(a), "ok": i != 1, "energy": p.energy,
                                 "forces": p.forces.tolist(), "stress": p.stress.tolist(), "wall_s": 1.5,
                                 "details": {"converged": i != 1, "iterations": 9}}))
    (job / "results.jsonl").write_text("\n".join(lines) + '\n{"frame_id": "torn')
    recs = lab.read_job(frames, job)
    assert [r.status for r in recs] == ["ok", "failed", "ok", "failed", "failed"]
    assert recs[3].details["errors"] == ["no result from the worker"]
    assert recs[0].details["iterations"] == 9 and recs[0].provenance["job"] == str(job)
    assert lab.missing == 2
    # a job read while it runs, or after its machine was lost: frames without a line stay unlabelled
    part = lab.read_job(frames, job, [{"round": k} for k in range(5)], missing="skip")
    assert [frame_id(r) for r in (frames[0], frames[1], frames[2])] == [r.frame_id for r in part]
    assert [r.status for r in part] == ["ok", "failed", "ok"] and lab.missing == 2
    assert [r.provenance["round"] for r in part] == [0, 1, 2]
    with pytest.raises(ValueError):
        lab.read_job(frames, job, missing="retry")


def test_loupdft_labeller_runs_its_worker_command_and_reads_what_it_wrote(tmp_path, monkeypatch):
    fake = tmp_path / "fake_worker.py"
    fake.write_text(textwrap.dedent("""
        import json, sys
        import numpy as np
        job = sys.argv[1]
        spec = json.load(open(job + "/job.json"))
        assert spec["protocol"]["code"] == "loupdft" and "--loupdft-root" in sys.argv
        with open(job + "/results.jsonl", "w") as fh:
            for r in spec["frames"]:
                n = len(r["numbers"])
                fh.write(json.dumps({"frame_id": r["frame_id"], "ok": True, "energy": -3.0 * n,
                                     "forces": [[0.0, 0.0, 0.0]] * n, "stress": None,
                                     "details": {"converged": True}}) + "\\n")
        json.dump({"code": {"git": "fake"}}, open(job + "/worker.json", "w"))
    """))
    monkeypatch.setattr(ldft, "WORKER", fake)
    lab = ldft.LoupDFTLabeller(_ldft_protocol(tmp_path), tmp_path / "w", python=sys.executable,
                               loupdft_root=str(tmp_path))
    frames = [tag(_cell(s), trajectory_id="t", time=s) for s in range(2)]
    recs = lab.label(frames)
    assert [r.status for r in recs] == ["ok", "ok"]
    assert recs[0].provenance["code_version"] == {"git": "fake"}
    assert "fake_worker.py" in (lab.jobs[-1] / "worker.log").read_text()


def test_loupdft_worker_finds_the_protocols_pseudopotentials_by_name_in_another_folder(tmp_path):
    from loupgym.active.labellers import loupdft_worker as w
    proto = _ldft_protocol(tmp_path).with_pseudo_hashes().to_dict()
    assert w.pseudopotentials(proto) == {"Cu": str(tmp_path / "Cu.upf")}
    vm = tmp_path / "vm"
    vm.mkdir()
    with pytest.raises(SystemExit):
        w.pseudopotentials(proto, vm)                    # no file there
    (vm / "Cu.upf").write_text("pseudo")
    assert w.pseudopotentials(proto, vm) == {"Cu": str(vm / "Cu.upf")}
    (vm / "Cu.upf").write_text("another pseudo")
    with pytest.raises(SystemExit):
        w.pseudopotentials(proto, vm)                    # same name, other content


def test_loupdft_labeller_refuses_a_protocol_of_another_code(tmp_path):
    with pytest.raises(ValueError):
        ldft.LoupDFTLabeller(Protocol(code="qe"), tmp_path)
    with pytest.raises(ValueError):
        ldft.LoupDFTLabeller(Protocol(code="loupdft"), tmp_path)
