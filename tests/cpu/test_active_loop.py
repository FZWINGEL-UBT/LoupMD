"""loupgym.active: the synthetic twin, the loop on it, the trainers' wrappers, exploration and the CLI."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read

from loupgym.active.bench import BenchConfig, arm_config, labels_to_reach, run_bench, twin_campaign
from loupgym.active.explore import Condition, EngineExplorer
from loupgym.active.frames import Prediction, frame_id, reference, tag, with_labels
from loupgym.active.student import WEIGHT_KEY, DistillStudentTrainer, training_set
from loupgym.active.teacher import FinetuneTeacherTrainer, teacher_strategy
from loupgym.active.twin import STUDENT_PRESETS, TEACHER_BASIS, Neigh, World, WorldConfig
from loupgym.cli import main

SMALL = dict(prod_traj=12, margin_traj=4, frames_per_traj=10, test_traj=4, test_frames_per_traj=5, eval_traj=6,
             eval_frames_per_traj=10, divacancy_prob=0.25)


@pytest.fixture(scope="module")
def worlds():
    return {s: World(WorldConfig(seed=s, **SMALL)) for s in (0, 1)}


# ---------------------------------------------------------------- the twin
def test_twin_forces_and_design_matrices_are_gradients_of_their_energies(worlds):
    w = worlds[0]
    a = w.frames[3].copy()
    nb = Neigh.of(a)
    e, f, _ = w.truth.evaluate(nb)
    h = 1e-5
    for atom, ax in ((0, 0), (5, 2), (17, 1)):
        p, m = a.copy(), a.copy()
        p.positions[atom, ax] += h
        m.positions[atom, ax] -= h
        fd = -(w.truth.evaluate(Neigh.of(p))[0] - w.truth.evaluate(Neigh.of(m))[0]) / (2 * h)
        assert f[atom, ax] == pytest.approx(fd, abs=1e-6)
        for basis in (TEACHER_BASIS, STUDENT_PRESETS["accurate"]):
            XE_p, _ = basis.design(Neigh.of(p))
            XE_m, _ = basis.design(Neigh.of(m))
            _, XF = basis.design(nb)
            assert np.allclose(XF[3 * atom + ax], -(XE_p - XE_m) / (2 * h), atol=1e-6)
    assert np.allclose(f.sum(axis=0), 0.0, atol=1e-10)


def test_twin_zero_shot_teacher_is_wrong_most_where_the_pool_is_rare(worlds):
    w = worlds[0]
    pool = w.index["pool"]
    vac = [k for k in pool if len(w.frames[k]) < 32]
    full = [k for k in pool if len(w.frames[k]) == 32 and w.frames[k].info["stratum"] == "production"]
    assert vac and full

    def rmse(ks):
        return float(np.sqrt(np.mean(np.concatenate([np.sum((w.F[k] - w.F0[k]) ** 2, axis=1) / 3 for k in ks]))))

    assert rmse(vac) > 3 * rmse(full)


# ---------------------------------------------------------------- the loop on the twin
@pytest.mark.parametrize("seed", [0, 1])
def test_loop_reaches_the_target_with_fewer_labels_than_random(worlds, seed):
    w = worlds[seed]
    curves = {}
    for arm in ("S1", "S3"):
        res = twin_campaign(w, arm_config(arm, seed=seed, batch=8, label_cap=48, preset="accurate")).run()
        curves[arm] = res.curve
        assert [c["labels"] for c in res.curve] == list(range(8, 49, 8))
    b1, b3 = labels_to_reach(curves["S1"], 0.003), labels_to_reach(curves["S3"], 0.003)
    assert b3 < b1, (curves, b1, b3)


def test_stop_rule_stops_on_target_with_the_true_error_below_it_and_a_calibrated_bound(worlds):
    w = worlds[0]
    camp = twin_campaign(w, arm_config("S3", seed=0, batch=None, label_cap=300, preset="accurate", target=0.003))
    res = camp.run()
    assert res.limit == "target", res.stop
    assert camp.evaluate(res.student) < 0.003
    assert len(res.history) >= 3 and all(r.e_SD.hi < 0.003 for r in res.history[-2:])
    cov = [e["coverage_of_bound"] for e in res.events if "coverage_of_bound" in e]
    assert cov and 0.7 <= cov[-1] <= 1.0                 # after the first calibration
    s = res.summary()
    json.dumps(s, default=float)
    assert s["labels"] == res.labels and s["history"][0]["round"] == 0


def test_campaign_counts_failed_frames_and_never_trains_on_them(worlds, tmp_path):
    from loupgym.active.labellers import FunctionLabeller
    from loupgym.active.protocol import Protocol
    from loupgym.active.store import LabelStore

    w = worlds[1]
    fn0 = w.label_fn()
    bad = {frame_id(a) for a in w.subset("pool")[::5]}

    def fn(atoms, attempt):
        if frame_id(atoms) in bad:
            raise RuntimeError("SCF did not converge")
        return fn0(atoms, attempt)

    camp = twin_campaign(w, arm_config("S3", seed=1, batch=8, label_cap=32, preset="fast50"))
    camp.labeller = FunctionLabeller(Protocol(code="analytic"), fn)
    camp.store = LabelStore(tmp_path / "store")
    res = camp.run()
    assert res.failed > 0
    assert not bad & {frame_id(a) for a in camp.D}
    summary = camp.store.summary()[camp.labeller.protocol_hash]
    assert summary["failed"] == res.failed and summary["ok"] == len(camp.D) + len(camp.test)


def test_benchmark_writes_curves_dsf_and_its_table(tmp_path):
    cfg = BenchConfig(seeds=(0,), arms=("S0", "S1", "S3"), batch=8, label_cap=24, preset="accurate",
                      taus=(0.01, 0.003), world=SMALL, n_boot=100)
    res = run_bench(cfg, tmp_path / "b")
    assert set(res["table"]) == {"0.010000", "0.003000"}
    row = res["table"]["0.003000"]
    assert "DSF S3 vs S1" in row and "DSF S3 vs S0" in row and len(row["B*"]["S3"]) == 1
    assert (tmp_path / "b" / "bench.md").read_text().startswith("Replay benchmark")
    assert labels_to_reach([{"labels": 8, "eval": 0.02}, {"labels": 16, "eval": 0.005}], 0.01) == pytest.approx(
        8 + 8 * np.log(2) / np.log(4))
    assert labels_to_reach([{"labels": 8, "eval": 0.02}], 0.01) == float("inf")


# ---------------------------------------------------------------- the real back ends' wrappers
def test_student_training_set_weights_dft_and_teacher_labels_and_harvests():
    a = tag(bulk("Cu", cubic=True), trajectory_id="t")
    dft = [with_labels(a, Prediction(-14.0, np.zeros((4, 3))))]
    pool = []
    for k in range(3):
        b = a.copy()
        b.positions[0, 0] += 0.01 * (k + 1)
        pool.append(tag(b, trajectory_id="t", time=k + 1))
    teacher = [Prediction(-14.0, np.full((4, 3), 0.1 * k)) for k in range(3)]
    student = [Prediction(-14.0, np.zeros((4, 3))) for _ in range(3)]
    frames, w = training_set(dft, pool, teacher, [1.0, 0.5, 0.2], student=student, harvest=1)
    assert list(w) == [3.0, 1.0, 0.5, 0.2, 0.2]
    assert [f.info["is_dft"] for f in frames] == [True, False, False, False, False]
    assert np.allclose(reference(frames[-1]).forces, 0.2)         # the worst student frame again
    assert "is_dft" not in dft[0].info


def test_distill_student_trainer_hands_auto_distill_weighted_teacher_frames(tmp_path):
    seen = {}

    def fake_distill(**kw):
        seen.update(kw)
        return SimpleNamespace(bundle_path=tmp_path / "s.loup", gate_passed=True, md_parity_passed=False,
                               speed_us_per_atom=1.0, test_f_mev=20.0)

    a = tag(bulk("Cu", cubic=True), trajectory_id="t")
    dft = with_labels(a, Prediction(-14.0, np.zeros((4, 3))))
    dft.info["is_dft"] = True
    b = with_labels(a, Prediction(-13.9, np.zeros((4, 3))))
    b.positions[0, 0] += 0.02
    b.info["is_dft"] = False
    tr = DistillStudentTrainer(tmp_path / "w", distill_fn=fake_distill,
                               model_factory=lambda p, device=0: SimpleNamespace(bundle=p))
    model = tr.fit([dft, b], [3.0, 0.25], preset="fast50")
    assert seen["md_weight_key"] == WEIGHT_KEY and seen["speed"] == "fast50" and seen["dft_weight"] == 3.0
    assert seen["no_teacher_aug"] is True
    md = read(seen["md_data"], ":")
    assert len(md) == 1 and md[0].info[WEIGHT_KEY] == 0.25
    assert len(read(seen["dft_data"], ":")) == 1
    assert model.validation_ok is False and tr.report["teacher_frames"] == 1


def test_finetune_teacher_trainer_writes_weights_and_picks_the_strategy_by_size(tmp_path):
    calls = []

    def fake_ft(**kw):
        calls.append(kw)
        return SimpleNamespace(bundle_path=tmp_path / f"t{len(calls)}.loup", wall_time_s=1.0, gate_passed=True)

    a = tag(bulk("Cu", cubic=True), trajectory_id="t")
    frames = [with_labels(a, Prediction(-14.0, np.zeros((4, 3))))] * 3
    tr = FinetuneTeacherTrainer("mh1", tmp_path / "w", head="omat_pbe", finetune_fn=fake_ft,
                                model_factory=lambda p, head=None, device=0: SimpleNamespace(bundle=p))
    m = tr.fit(frames, [1.0, 2.0, 0.5])
    assert calls[0]["strategy"] == "readout" and calls[0]["model"] == "mh1" and calls[0]["head"] == "omat_pbe"
    assert [f.info["distill_weight"] for f in read(calls[0]["train_data"], ":")] == [1.0, 2.0, 0.5]
    assert m.bundle == tmp_path / "t1.loup"
    assert teacher_strategy(50, "mh1") == "top" and teacher_strategy(50, "omat0-medium") == "full"
    assert teacher_strategy(500, "MH-1") == "full"
    with pytest.raises(ValueError):
        tr.zero_shot()


def test_prepare_datasets_takes_md_weights_from_the_given_key():
    from loupgym.data import prepare_datasets

    frames = []
    for k in range(12):
        a = bulk("Cu", cubic=True).repeat((2, 1, 1))
        a.positions[0, 0] += 0.01 * k
        b = with_labels(a, Prediction(-28.0 + 0.01 * k, np.random.default_rng(k).normal(0, 0.1, (8, 3))))
        b.info["al_weight"] = 0.1 * (k + 1)
        frames.append(b)
    prep = prepare_datasets(md_data=frames, md_weight_key="al_weight")
    got = sorted(round(f.info["distill_weight"], 6) for f in prep.train_frames + prep.val_frames + prep.test_frames)
    assert got == sorted(round(0.1 * (k + 1), 6) for k in range(12))
    plain = prepare_datasets(md_data=frames)
    assert {f.info.get("distill_weight", 1.0) for f in plain.train_frames} == {1.0}


class _WalkEngine:
    """What the explorer uses of an engine: positions take a random step per block."""

    def __init__(self, bundle):
        self.bundle = bundle

    def set_system(self, numbers, masses, skin=0.5):
        self.n = len(numbers)

    def set_state(self, positions, velocities, cell):
        self.pos = np.array(positions, dtype=float)

    def run_langevin(self, n_steps, dt_fs=1.0, temp_k=300.0, friction_per_fs=0.01, seed=0):
        self.pos += np.random.default_rng(seed).normal(0.0, 0.01, self.pos.shape)

    def get_state(self):
        return self.pos.copy(), np.zeros_like(self.pos), np.zeros_like(self.pos), 0.0


class _StickyCellEngine:
    """Keeps the first cell it is given after ``set_system``, as the ILMLIP engine did in M0: its energy is that
    cell's first length, so a stale cell shows."""

    sets = 0

    def __init__(self, bundle, device_id=0):
        self.cell = None

    def set_system(self, numbers, masses, skin=0.5):
        self.cell = None
        _StickyCellEngine.sets += 1

    def evaluate(self, positions, cell, compute_stress=True):
        if self.cell is None:
            self.cell = np.array(cell, dtype=float)
        pos = np.asarray(positions, dtype=float)
        return float(self.cell[0, 0]), -1e-3 * pos, (np.eye(3) * 1e-3 if compute_stress else None)

    def set_state(self, positions, velocities, cell):
        self.pos = np.array(positions, dtype=float)
        if self.cell is None:
            self.cell = np.array(cell, dtype=float)

    def run_langevin(self, n_steps, dt_fs=1.0, temp_k=300.0, friction_per_fs=0.01, seed=0):
        pass

    def get_state(self):
        return self.pos.copy(), np.zeros_like(self.pos), np.zeros_like(self.pos), 0.0


def test_student_engines_set_their_system_again_when_the_cell_changes(tmp_path):
    import loupmd

    from loupgym.active.teacher import BundleModel

    ckpt = tmp_path / "s.model"
    ckpt.write_bytes(b"never unpickled here")
    ff = loupmd.load(str(ckpt), engine_factory=_StickyCellEngine, trusted=True, probe=lambda path: None,
                     ensure_bundle=lambda path, numbers, **kw: path.with_name("s.loup"))
    a = bulk("Cu", cubic=True)
    b = a.copy()
    b.set_cell(a.cell.array * 1.02, scale_atoms=True)
    _StickyCellEngine.sets = 0
    got = [p.energy for p in BundleModel("s.loup", forcefield=ff).predict([a, a, b, a])]
    assert got == pytest.approx([a.cell[0, 0], a.cell[0, 0], b.cell[0, 0], a.cell[0, 0]])
    assert _StickyCellEngine.sets == 3                      # not again for the second frame of the same cell
    # the explorer: each trajectory sets its system, so the strained condition runs in its own cell
    conds = [Condition("T300", trajectories=1, frames=1), Condition("strain", strain=1.02, trajectories=1, frames=1)]
    _StickyCellEngine.sets = 0
    model = BundleModel("s.loup", forcefield=ff)
    frames = EngineExplorer([a], conds, seed=1)(0, model)
    assert _StickyCellEngine.sets == 2 and ff.engine.cell[0, 0] == pytest.approx(a.cell[0, 0] * 1.02)
    assert np.allclose(frames[-1].cell.array, a.cell.array * 1.02)


def test_engine_explorer_tags_trajectories_in_time_order_with_the_conditions(tmp_path):
    base = bulk("Cu", cubic=True)
    conds = [Condition("T300", trajectories=2, frames=3), Condition("strain", stratum="margin", strain=1.02,
                                                                    trajectories=1, frames=2)]
    ex = EngineExplorer([base], conds, engine_factory=_WalkEngine, seed=1)
    frames = ex(2, SimpleNamespace(bundle="s.loup"))
    assert len(frames) == 2 * 3 + 2
    assert [f.info["trajectory_id"] for f in frames[:3]] == ["r2-T300-s0-t0"] * 3
    assert [f.info["time"] for f in frames[:3]] == [0, 1, 2]
    assert frames[-1].info["stratum"] == "margin"
    assert np.allclose(frames[-1].cell.array, base.cell.array * 1.02)
    assert len({frame_id(f) for f in frames}) == len(frames)
    assert frame_id(ex(3, SimpleNamespace(bundle="s.loup"))[0]) != frame_id(frames[0])


# ---------------------------------------------------------------- CLI
def test_cli_loop_bench_label_and_status(tmp_path, capsys):
    out = tmp_path / "bench"
    world = [f"--world={k}={v}" for k, v in SMALL.items()]
    assert main(["loop", "bench", "--seeds", "0", "--arms", "S1,S3", "--batch", "8", "--cap", "16", "--taus", "5",
                 "-o", str(out), "--quiet", *world]) == 0
    assert json.loads((out / "bench.json").read_text())["config"]["arms"] == ["S1", "S3"]
    assert main(["loop", "bench", "--arms", "S9", "-o", str(out), "--quiet"]) == 1
    assert main(["loop"]) == 2
    (tmp_path / "Cu.upf").write_text("pseudo")
    proto = {"code": "loupdft", "xc": "pbe", "pseudopotentials": [["Cu", str(tmp_path / "Cu.upf")]],
             "ecut_ev": 400.0, "kpts": [1, 1, 1]}
    (tmp_path / "p.json").write_text(json.dumps(proto))
    from ase.io import write
    write(tmp_path / "f.extxyz", [bulk("Cu", cubic=True)], format="extxyz")
    assert main(["loop", "label", "--frames", str(tmp_path / "f.extxyz"), "--protocol", str(tmp_path / "p.json"),
                 "--store", str(tmp_path / "s"), "--write-only"]) == 0
    assert "job written" in capsys.readouterr().out
    assert main(["loop", "status", "--store", str(tmp_path / "s")]) == 0
    assert json.loads(capsys.readouterr().out) == {}
