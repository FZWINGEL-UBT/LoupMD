"""loupgym.active: novelty, the error model, selection, the audit's rates, the controller, folds and committees."""
from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from loupgym.active.audit import Interval, audit, conformal_factor, coverage, rmse_interval
from loupgym.active.controller import ControllerConfig, RoundRecord, decide
from loupgym.active.errmodel import ErrorModel, diagnostics, frame_score, topk
from loupgym.active.frames import Prediction, tag, with_labels
from loupgym.active.novelty import Novelty, split_by_frame
from loupgym.active.select import (Posterior, SelectConfig, Selector, batch_shares, draw_audit, plausible,
                                   teacher_weights)
from loupgym.active.teacher import Committee, assign_folds, block_of, update_committee


# ---------------------------------------------------------------- novelty
def test_leverage_is_low_inside_the_labelled_set_and_high_outside_or_for_new_species():
    rng = np.random.default_rng(0)
    H = rng.normal(size=(400, 6))
    Z = np.full(400, 29)
    nov = Novelty(seed=0).fit([H[:200], H[200:]], [Z[:200], Z[200:]])
    inside = nov.score(rng.normal(size=(50, 6)), np.full(50, 29))["leverage"]
    outside = nov.score(rng.normal(size=(50, 6)) + 8.0, np.full(50, 29))["leverage"]
    assert np.median(outside) > 20 * np.median(inside)
    new = nov.score(rng.normal(size=(3, 6)), np.array([29, 28, 29]))
    assert np.isinf(new["leverage"][1]) and np.isfinite(new["leverage"][[0, 2]]).all()
    parts = split_by_frame(np.arange(7), [3, 4])
    assert [list(p) for p in parts] == [[0, 1, 2], [3, 4, 5, 6]]


# ---------------------------------------------------------------- error model
def test_error_model_fit_recovers_its_parameters_from_out_of_fold_errors():
    rng = np.random.default_rng(1)
    n = 6000
    spread = rng.gamma(2.0, 0.01, n)
    lev = rng.gamma(1.0, 0.2, n)
    Z = rng.choice([8, 38], n)
    e0 = {8: 0.05, 38: 0.08}
    truth = ErrorModel(a=1.6, b=0.7, c=2.5, e0=e0)
    sigma = truth.raw(spread, lev, Z)
    errors = np.linalg.norm(rng.normal(size=(n, 3)) * sigma[:, None], axis=1) / np.sqrt(3.0)
    fit = ErrorModel.fit(spread, lev, Z, errors, e0)
    assert fit.a == pytest.approx(1.6, rel=0.1)
    assert fit.b == pytest.approx(0.7, rel=0.15)
    assert fit.c == pytest.approx(2.5, rel=0.4)
    no_spread = ErrorModel.fit(spread, lev, Z, errors, e0, use_spread=False)
    assert no_spread.a == 0.0 and no_spread.b > 0


def test_diagnostics_compare_the_ranking_with_leverage_alone():
    rng = np.random.default_rng(2)
    real = [np.abs(rng.normal(0, s, 32)) for s in np.linspace(0.01, 0.2, 40)]
    good = [r * rng.uniform(0.8, 1.2, r.shape) for r in real]
    lev = [rng.gamma(1.0, 1.0, 32) for _ in real]
    d = diagnostics(good, real, lev)
    assert d["spearman"] > 0.9 and d["better_than_leverage"] is True and d["precision"] >= 0.8
    assert diagnostics(good[:3], real[:3], lev[:3])["better_than_leverage"] is None
    assert topk(32) == 4 and topk(1000) == 50 and topk(2) == 2
    assert frame_score(np.array([3.0, 1.0, 2.0]), 2) == pytest.approx(13.0)


# ---------------------------------------------------------------- selection
def test_batch_shares_keep_the_audit_minimum_and_sum_to_the_batch():
    cfg = SelectConfig()
    for b in (0, 8, 16, 32, 64, 256):
        t, c, a = batch_shares(b, cfg)
        assert t + c + a == b and a == min(b, max(16, round(0.15 * b)))
    assert batch_shares(256, cfg) == (int(round(218 * 0.6 / 0.85)), 218 - int(round(218 * 0.6 / 0.85)), 38)
    assert batch_shares(64, cfg, audit=False)[2] == 0


def test_teacher_weights_are_one_below_half_the_target_and_fall_above():
    cfg = SelectConfig()
    e = [np.full(40, 0.004), np.full(40, 0.01), np.full(40, 0.02)]
    w = teacher_weights(e, 0.01, cfg)
    assert w[0] == 1.0 and w[1] == pytest.approx(0.2) and w[2] == pytest.approx(1.0 / 17.0)


def test_posterior_woodbury_update_matches_the_direct_inverse():
    rng = np.random.default_rng(3)
    L, new, probe = rng.normal(size=(30, 5)), rng.normal(size=(7, 5)), rng.normal(size=(4, 5))
    p = Posterior(L, 5, 0.5)
    p.add(new)
    direct = np.linalg.inv(0.5 * np.eye(5) + L.T @ L + new.T @ new)
    assert np.allclose(p.Ainv, direct)
    assert np.allclose(p.variance(probe), np.einsum("ij,jk,ik->i", probe, direct, probe))


def _frames(n, natoms=4):
    out = []
    for k in range(n):
        a = Atoms("Cu" * natoms, positions=np.arange(natoms * 3).reshape(natoms, 3) * 1.0 + k, cell=np.eye(3) * 30,
                  pbc=True)
        out.append(tag(a, trajectory_id=f"t{k}", stratum="production" if k % 2 == 0 else "margin"))
    return out


def test_targeted_picks_discount_environments_already_picked_and_coverage_goes_far_first():
    rng = np.random.default_rng(4)
    base = 0.3 * rng.normal(size=(4, 3)) + [6.0, 0.0, 0.0]          # a new environment
    feats = [base, base + 1e-6, 0.3 * rng.normal(size=(4, 3)) + [0.0, 0.0, 9.0], rng.normal(size=(4, 3))]
    labelled = [rng.normal(size=(40, 3))]
    frames = _frames(4)
    for a in frames:
        a.info["stratum"] = "production"
    e_hat = [np.full(4, 1.0), np.full(4, 1.0), np.full(4, 0.8), np.full(4, 0.1)]
    sel = Selector(feats, labelled, SelectConfig(ridge=1e-3))
    picks, scores = sel.targeted([0, 1, 2, 3], 2, e_hat, frames)
    assert picks[0] in (0, 1) and picks[1] == 2          # the twin of the first pick is discounted
    assert scores[picks[0]] > scores[2]
    sel = Selector(feats, labelled, SelectConfig(ridge=1e-3))
    picks, _ = sel.coverage([0, 1, 2, 3], 1)
    assert picks == [2]
    # the stratum weight halves a margin frame's value
    frames[2].info["stratum"] = "margin"
    sel = Selector(feats, labelled, SelectConfig(ridge=1e-3))
    picks, _ = sel.targeted([2, 3], 1, [np.full(4, 1.0), np.full(4, 1.0), np.full(4, 1.0), np.full(4, 0.9)], frames)
    assert picks == [3]


def test_audit_frames_come_from_the_production_stratum_only():
    frames = _frames(40)
    picks = draw_audit(frames, range(40), 10, np.random.default_rng(5))
    assert len(picks) == 10 and all(frames[i].info["stratum"] == "production" for i in picks)
    assert len(draw_audit(frames, range(40), 50, np.random.default_rng(5))) == 20


def test_plausibility_rejects_overlaps_teacher_holes_and_wells():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    cfg = SelectConfig()
    ok = Prediction(-3.5 * len(a), np.zeros((len(a), 3)))
    assert plausible(a, ok, cfg, -3.5)[0]
    b = a.copy()
    b.positions[1] = b.positions[0] + [0.8, 0.0, 0.0]
    assert not plausible(b, ok, cfg)[0]
    b.info["stratum"] = "contact"
    assert plausible(b, ok, cfg)[0]                      # contact frames are close on purpose
    hot = Prediction(ok.energy, np.full((len(a), 3), 20.0))
    assert "teacher force" in plausible(a, hot, cfg)[1]
    assert "window" in plausible(a, ok, cfg, -1.0)[1]
    a.info["parent_energy"] = ok.energy + 1.0
    assert "well" in plausible(a, ok, cfg)[1]


# ---------------------------------------------------------------- audit rates
def _block_errors(rng, n_blocks, per_block, rmse, rho=0.5):
    """Per-atom errors (32 atoms per frame) with a shared factor per block, overall RMS ``rmse``."""
    errs, blocks = [], []
    for b in range(n_blocks):
        s = rmse * np.sqrt(rng.gamma(1.0 / rho, rho))
        for _ in range(per_block):
            errs.append(np.abs(rng.normal(0.0, s, 32)))
            blocks.append(f"b{b}")
    return errs, blocks


def test_one_sided_bound_and_the_two_rounds_rule_hold_at_their_rates():
    rng = np.random.default_rng(6)
    target = 0.01
    single = two = 0
    sims = 600
    for _ in range(sims):
        his = []
        for _round in range(2):
            errs, blocks = _block_errors(rng, 12, 2, target)          # the true error sits at the target
            his.append(rmse_interval(errs, blocks, n_boot=400, rng=rng).hi)
        single += his[0] < target
        two += all(h < target for h in his)
    # a stop while the error sits at the target: one round's bound misses in about 8% of draws at 12 blocks
    # (nominal 5%; the percentile bootstrap missed in 14%), two rounds running in under 1% (the stated 5%)
    assert single / sims < 0.11
    assert two / sims < 0.025
    errs, blocks = _block_errors(rng, 12, 2, target)
    iv = rmse_interval(errs, blocks)
    assert iv.lo < iv.point < iv.hi
    assert rmse_interval(errs[:2], ["a", "a"]).hi == float("inf")


def test_split_conformal_bound_covers_at_the_stated_rate():
    rng = np.random.default_rng(7)
    hits, sims = 0, 4000
    for _ in range(sims):
        r = rng.lognormal(0.0, 0.7, 41)
        q = conformal_factor(r[:40], alpha=0.1)
        hits += r[40] <= q
    assert 0.885 <= hits / sims <= 0.93          # 37 / 41 = 0.902 exactly in expectation
    assert conformal_factor(np.ones(5), alpha=0.1) == float("inf")
    assert coverage([np.array([1.0, 3.0])], [np.array([2.0, 2.0])]) == 0.5


def test_audit_gives_all_three_errors_with_per_species_and_per_stratum_rows():
    a = tag(bulk("Cu", "fcc", a=3.6, cubic=True), trajectory_id="t0")
    frames, S, T = [], [], []
    rng = np.random.default_rng(8)
    for k in range(6):
        b = a.copy()
        b.info["trajectory_id"] = f"t{k % 3}"
        f = rng.normal(0, 0.1, (4, 3))
        frames.append(with_labels(b, Prediction(-14.0, f)))
        T.append(Prediction(-14.0, f + 0.02))
        S.append(Prediction(-14.0, f + 0.05))
    res = audit(frames, S, T, n_boot=200)
    assert res.e_TD.point == pytest.approx(0.02) and res.e_SD.point == pytest.approx(0.05)
    assert res.e_ST.point == pytest.approx(0.03) and res.blocks == 3
    assert res.per_species[29]["SD"] == pytest.approx(0.05) and res.per_stratum["production"]["TD"] == pytest.approx(0.02)


# ---------------------------------------------------------------- controller
def _rec(r, kind, labels, sd, td, st, sd_hi=None, ok=True, batch=32):
    iv = lambda x, hi=None: Interval(x, 0.9 * x, hi if hi is not None else 1.1 * x)
    return RoundRecord(r, kind, batch, labels, iv(sd, sd_hi), iv(td), iv(st), ok)


def test_controller_table():
    cfg = ControllerConfig(target=0.010, label_cap=600)
    # stop only on two rounds running below target, with validation passing
    h = [_rec(0, "dft", 64, 0.02, 0.02, 0.01), _rec(1, "dft", 96, 0.009, 0.008, 0.004, sd_hi=0.0095)]
    assert decide(h, cfg).action != "stop"
    h.append(_rec(2, "dft", 128, 0.008, 0.007, 0.004, sd_hi=0.0095))
    d = decide(h, cfg)
    assert d.action == "stop" and d.limit == "target"
    h[-1] = _rec(2, "dft", 128, 0.008, 0.007, 0.004, sd_hi=0.0095, ok=False)
    assert decide(h, cfg).action != "stop"
    # teacher's part larger: a DFT round, the batch doubling while the gain per label holds
    h = [_rec(0, "dft", 64, 0.05, 0.04, 0.02), _rec(1, "dft", 96, 0.04, 0.03, 0.02),
         _rec(2, "dft", 128, 0.032, 0.025, 0.015)]
    d = decide(h, cfg)
    assert d.action == "dft" and d.batch == 64
    # student's part larger: student round; escalate when e_ST's lower bound is above the target
    h = [_rec(0, "dft", 64, 0.05, 0.01, 0.03)]
    d = decide(h, cfg)
    assert d.action == "student" and d.escalate
    h = [_rec(0, "dft", 64, 0.012, 0.004, 0.0105), _rec(1, "student", 80, 0.0115, 0.004, 0.0105),
         _rec(2, "student", 96, 0.0113, 0.004, 0.0103)]
    assert decide(h, ControllerConfig(target=0.0125)).escalate   # e_ST fell less than 5% since the last
    h[-1] = _rec(2, "student", 96, 0.0113, 0.004, 0.0090)
    assert not decide(h, ControllerConfig(target=0.0125)).escalate
    # budget
    assert decide([_rec(0, "dft", 600, 0.05, 0.04, 0.02)], cfg).limit == "budget"
    # floor: the gain per 100 labels under 2% of the error, twice
    h = [_rec(0, "dft", 100, 0.0300, 0.03, 0.01), _rec(1, "dft", 200, 0.0299, 0.03, 0.01),
         _rec(2, "dft", 300, 0.0298, 0.03, 0.01)]
    d = decide(h, cfg)
    assert d.action == "stop" and d.limit == "floor (teacher)"


# ---------------------------------------------------------------- folds and committees
def test_folds_are_blocked_by_trajectory_kept_across_rounds_and_balanced():
    frames = [tag(bulk("Cu", cubic=True), trajectory_id=f"t{k // 5}", condition="T1") for k in range(40)]
    for k, a in enumerate(frames):
        a.positions[0, 0] += 0.01 * k
    rng = np.random.default_rng(9)
    folds = assign_folds(frames[:20], 4, rng)
    assert sorted(folds.values()) == [0, 1, 2, 3]
    more = assign_folds(frames, 4, rng, folds)
    assert all(more[b] == f for b, f in folds.items())
    sizes = np.bincount([more[block_of(a)] for a in frames], minlength=4)
    assert sizes.min() == sizes.max() == 10


class _MeanModel:
    def __init__(self, frames):
        self.n = len(frames)
        self.shift = float(np.mean([a.info["REF_energy"] for a in frames])) if frames else 0.0

    def predict(self, frames):
        return [Prediction(self.shift, np.full((len(a), 3), 0.001 * self.n)) for a in frames]


class _Trainer:
    def __init__(self):
        self.fits = []

    def fit(self, frames, weights=None):
        self.fits.append(len(frames))
        return _MeanModel(frames)


def test_committee_has_k_fold_members_and_a_member_on_everything():
    frames = []
    for k in range(12):
        a = tag(bulk("Cu", cubic=True), trajectory_id=f"t{k // 3}")
        a.positions[0, 0] += 0.01 * k
        frames.append(with_labels(a, Prediction(float(k), np.zeros((4, 3)))))
    folds = assign_folds(frames, 4, np.random.default_rng(0))
    tr = _Trainer()
    com = update_committee(tr, frames, None, folds, 4)
    assert tr.fits == [9, 9, 9, 9, 12] and len(com.members) == 4
    spread = Committee.spread(com.member_predictions(frames[:2]))
    assert spread[0].shape == (4,) and np.allclose(spread[0], 0.0)
    oof = com.oof_errors(frames)
    assert len(oof) == 12 and all(e.shape == (4,) for e in oof)
    assert np.allclose(oof[0], 0.009)          # the member of 9 frames: forces 0.009, labels 0
