"""One round and a campaign of the active-learning loop (plan section 4), over pluggable back ends.

A ``Campaign`` needs:

- ``labeller``: a ``labellers.Labeller`` (``loupdft``, ``replay``, or the twin's analytic "DFT");
- ``teacher_trainer``: ``zero_shot()`` and ``fit(frames, weights)``, each giving a model with ``predict``;
- ``student_trainer``: ``fit(frames, weights, preset)``;
- ``features(frames)``: per-atom foundation features (label-free, cached by the caller);
- ``explorer(round, student)``: the round's pool of tagged frames;
- optionally a frozen test set (labelled in round 0, never trained on), a ``store`` and an initial student.

Round 0 has no DFT yet: it labels the frozen test, 32 random production frames (the zero-shot models' first
audit; they also give ``e0`` per species) and 32 coverage frames. Round r then runs: teacher pass on the pool,
novelty against D, the error estimate, routing and the batch (audit, targeted, coverage), labels, the audit with
the conformal calibration and the error model's diagnostic, the controller's decision, and unless it stops the
teacher update (K fold members and one on all of D, accepted only if its frozen-test error is not worse), the
error model refit on out-of-fold errors, and the student update.

``strategy`` selects the replay benchmark's arms (plan 6): ``loop`` (S3), ``random`` (S1: random frames, teacher
fine-tuned, student distilled), ``dft_only`` (S0: random frames, student on DFT alone), ``coverage`` (S2: one
label-free batch, picked in rounds by the same greedy rule).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

import numpy as np
from ase import Atoms

from .audit import AuditResult, Interval, audit, conformal_factor
from .controller import ControllerConfig, Decision, RoundRecord, decide
from .errmodel import ErrorModel, diagnostics
from .frames import Prediction, atom_errors, force_rmse, frame_id, reference, with_labels
from .novelty import Novelty, split_by_frame
from .select import (Batch, SelectConfig, Selector, batch_shares, draw_audit, draw_random, plausible,
                     teacher_weights)
from .student import training_set
from .teacher import Committee, assign_folds, block_of, update_committee

STRATEGIES = ("loop", "random", "dft_only", "coverage")
NAN = Interval(float("nan"), float("nan"), float("nan"))


@dataclass
class LoopConfig:
    target: float = 0.015                     # eV/A: student against DFT, force RMSE per component
    label_cap: int = 600                      # proposed cap per campaign (plan 11, open)
    strategy: str = "loop"
    k_members: int = 4
    errmodel: bool = True                     # ablation: False sends the targeted share to coverage
    committee: bool = True                    # ablation: False drops the spread term
    audit: bool = True                        # ablation: False drops the audit share (no stop on target)
    soft_weights: bool = True                 # ablation: False gives every teacher label weight 1
    select: SelectConfig = field(default_factory=SelectConfig)
    fixed_batch: int | None = None            # a constant batch per round (benchmarks); None: the controller's
    max_rounds: int = 40
    round0_random: int = 32
    round0_coverage: int = 32
    dft_weight: float = 3.0
    harvest: int = 0
    presets: tuple[str, ...] = ("fast50", "balanced", "accurate")
    preset: str = "fast50"
    escalate: bool = True
    dual_student_from: int = 100              # labels from which a DFT-only student competes
    conformal_alpha: float = 0.1
    n_boot: int = 1000
    without_d3: bool = False                  # train and audit on labels without the protocol's D3 part
    seed: int = 0
    controller: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy {self.strategy!r}: expected one of {STRATEGIES}")

    def controller_config(self) -> ControllerConfig:
        return ControllerConfig(target=self.target, label_cap=self.label_cap, **self.controller)


@dataclass
class CampaignResult:
    stop: str
    limit: str
    labels: int
    test_labels: int
    failed: int
    rejected: int
    preset: str
    history: list
    curve: list
    events: list
    student: object = None
    teacher: object = None

    def summary(self) -> dict:
        d = {k: getattr(self, k) for k in ("stop", "limit", "labels", "test_labels", "failed", "rejected", "preset",
                                            "curve", "events")}
        d["history"] = [r.to_dict() for r in self.history]
        return d


def _numbers(frames):
    return [a.numbers for a in frames]


class Campaign:
    def __init__(self, cfg: LoopConfig, *, labeller, teacher_trainer, student_trainer, features: Callable,
                 explorer: Callable, frozen_test: Sequence[Atoms] = (), store=None, initial_student=None,
                 evaluate: Callable | None = None, log: Callable | None = None):
        self.cfg = cfg
        self.labeller, self.teacher_trainer, self.student_trainer = labeller, teacher_trainer, student_trainer
        self.features, self.explorer = features, explorer
        self.frozen_test = list(frozen_test)
        self.store = store
        self.evaluate = evaluate
        self.log = log or (lambda msg: None)
        self.rng = np.random.default_rng(cfg.seed)
        self.D: list[Atoms] = []
        self.test: list[Atoms] = []
        self.seen: set[str] = set()
        self.folds: dict = {}
        self.history: list[RoundRecord] = []
        self.curve: list[dict] = []
        self.events: list[dict] = []
        self.failed = self.rejected = 0
        self.preset = cfg.preset
        self.e0: dict = {}
        self.errmodel: ErrorModel | None = None
        self.committee: Committee | None = None
        self.student = initial_student
        self.coverage_instead = False
        self.decision: Decision | None = None
        self.stop_reason, self.limit = "", ""

    # ------------------------------------------------------------------ labels
    def _label(self, frames: Sequence[Atoms], round_: int, shares: dict, scores: dict) -> dict[str, Atoms]:
        if not len(frames):
            return {}
        prov = [{"round": round_, "share": shares.get(i, ""), "score": scores.get(i)} for i in range(len(frames))]
        records = self.labeller.label(frames, provenance=prov)
        if self.store is not None:
            self.store.extend(records)
        out = {}
        for a, rec in zip(frames, records):
            self.seen.add(frame_id(a))
            if rec.ok:
                out[frame_id(a)] = with_labels(a, rec.prediction(without_d3=self.cfg.without_d3))
            elif rec.status == "failed":
                self.failed += 1
            else:
                self.rejected += 1
        return out

    # ------------------------------------------------------------------ estimates on a pool
    def _estimate(self, pool: Sequence[Atoms]) -> dict:
        """Teacher, members, student, leverage and ``e_hat`` on ``pool``."""
        t = self.committee.predict(pool)
        members = self.committee.member_predictions(pool) if self.committee.members else []
        spread = Committee.spread(members) if members else [np.zeros(len(a)) for a in pool]
        feats = self.features(pool)
        if self.D:
            nov = Novelty(seed=self.cfg.seed).fit(self.features(self.D), _numbers(self.D))
            lev = split_by_frame(nov.score(feats, _numbers(pool))["leverage"], [len(a) for a in pool])
        else:
            lev = [np.full(len(a), np.inf) for a in pool]
        if self.errmodel is not None:
            raw = [self.errmodel.raw(s, l, a.numbers) for s, l, a in zip(spread, lev, pool)]
        else:
            raw = [np.zeros(len(a)) for a in pool]
        scale = self.errmodel.scale if self.errmodel is not None else 1.0
        return {"teacher": t, "spread": spread, "leverage": lev, "raw": raw, "e_hat": [scale * r for r in raw],
                "features": feats}

    # ------------------------------------------------------------------ updates
    def _leave_fold_out_leverage(self) -> list[np.ndarray]:
        out = [None] * len(self.D)
        for k in range(self.cfg.k_members):
            inside = [i for i, a in enumerate(self.D) if self.folds[block_of(a)] != k]
            held = [i for i, a in enumerate(self.D) if self.folds[block_of(a)] == k]
            if not held:
                continue
            if not inside:
                for i in held:
                    out[i] = np.full(len(self.D[i]), np.inf)
                continue
            nov = Novelty(seed=self.cfg.seed).fit(self.features([self.D[i] for i in inside]),
                                                  [self.D[i].numbers for i in inside])
            sc = nov.score(self.features([self.D[i] for i in held]), [self.D[i].numbers for i in held])["leverage"]
            for i, v in zip(held, split_by_frame(sc, [len(self.D[i]) for i in held])):
                out[i] = v
        return out

    def _update_teacher(self, round_: int) -> dict:
        cfg = self.cfg
        info = {}
        if cfg.strategy == "dft_only":
            return info
        t0 = time.perf_counter()
        k = cfg.k_members if (cfg.strategy == "loop") else 0
        self.folds = assign_folds(self.D, max(k, 1), self.rng, self.folds)
        if k:
            new = update_committee(self.teacher_trainer, self.D, None, self.folds, k)
        else:
            new = Committee(self.teacher_trainer.fit(self.D), [], dict(self.folds))
        accept = True
        if self.test and self.committee is not None:
            ref = [reference(a) for a in self.test]
            old_e = force_rmse([atom_errors(p, r) for p, r in zip(self.committee.predict(self.test), ref)])
            new_e = force_rmse([atom_errors(p, r) for p, r in zip(new.predict(self.test), ref)])
            info.update(test_e_TD_old=old_e, test_e_TD_new=new_e)
            accept = new_e <= old_e * (1.0 + 1e-9) or round_ == 0
        if accept:
            self.committee = new
        info["teacher_accepted"] = accept
        info["teacher_s"] = round(time.perf_counter() - t0, 3)
        if accept and cfg.strategy == "loop" and self.committee.members:
            oof = self.committee.oof_errors(self.D)
            spread = Committee.spread(self.committee.member_predictions(self.D))
            lev = self._leave_fold_out_leverage()
            Z = np.concatenate([a.numbers for a in self.D])
            scale = self.errmodel.scale if self.errmodel is not None else 1.0
            self.errmodel = ErrorModel.fit(np.concatenate(spread), np.concatenate(lev), Z, np.concatenate(oof),
                                           self.e0, use_spread=cfg.committee)
            self.errmodel.scale = scale
            info["errmodel"] = {k_: v for k_, v in self.errmodel.to_dict().items() if k_ in ("a", "b", "c", "scale")}
        return info

    def _update_student(self, pool: Sequence[Atoms], round_: int, escalate: bool) -> dict:
        cfg = self.cfg
        info = {}
        if escalate and cfg.escalate and self.preset in cfg.presets:
            i = cfg.presets.index(self.preset)
            if i + 1 < len(cfg.presets):
                info["preset_from"] = self.preset
                self.preset = cfg.presets[i + 1]
                info["preset_to"] = self.preset
        t0 = time.perf_counter()
        if cfg.strategy == "dft_only":
            self.student = self.student_trainer.fit(self.D, np.ones(len(self.D)), self.preset)
        else:
            if hasattr(self.student_trainer, "teacher_bundle") and getattr(self.committee.teacher, "bundle", None):
                # a real trainer relabels the teacher frames with its teacher bundle: the current one
                self.student_trainer.teacher_bundle = self.committee.teacher.bundle
            est = self._estimate(pool)
            if cfg.strategy == "loop" and cfg.errmodel and cfg.soft_weights and self.errmodel is not None:
                w = teacher_weights(est["e_hat"], cfg.target, cfg.select)
            else:
                w = np.ones(len(pool))
            s_pool = self.student.predict(pool) if (cfg.harvest and self.student is not None) else None
            frames, weights = training_set(self.D, pool, est["teacher"], w, dft_weight=cfg.dft_weight,
                                           student=s_pool, harvest=cfg.harvest)
            self.student = self.student_trainer.fit(frames, weights, self.preset)
            info["teacher_weight_mean"] = float(np.mean(w)) if len(w) else None
            if cfg.dual_student_from and len(self.D) >= cfg.dual_student_from and self.test:
                alt = self.student_trainer.fit(self.D, np.ones(len(self.D)), self.preset)
                ref = [reference(a) for a in self.test]
                e_a = force_rmse([atom_errors(p, r) for p, r in zip(self.student.predict(self.test), ref)])
                e_b = force_rmse([atom_errors(p, r) for p, r in zip(alt.predict(self.test), ref)])
                info.update(dual_test_distilled=e_a, dual_test_dft_only=e_b)
                if e_b < e_a:
                    self.student = alt
                    info["dual_kept"] = "dft_only"
        info["student_s"] = round(time.perf_counter() - t0, 3)
        if self.evaluate is not None:
            self.curve.append({"round": round_, "labels": len(self.D), "preset": self.preset,
                               "eval": float(self.evaluate(self.student))})
        return info

    # ------------------------------------------------------------------ rounds
    def round0(self) -> None:
        cfg = self.cfg
        pool = self.explorer(0, self.student)
        if self.frozen_test:
            lab = self._label(self.frozen_test, 0, {}, {})
            self.test = [lab[frame_id(a)] for a in self.frozen_test if frame_id(a) in lab]
        self.committee = Committee(self.teacher_trainer.zero_shot(), [], {})
        avail = list(range(len(pool)))
        rand = draw_audit(pool, avail, cfg.round0_random, self.rng)
        rest = [i for i in avail if i not in set(rand)]
        if cfg.strategy in ("loop", "coverage"):
            sel = Selector(self.features([pool[i] for i in rest]), [], cfg.select)
            local, _ = sel.coverage(list(range(len(rest))), cfg.round0_coverage)
            extra = [rest[i] for i in local]
        else:
            extra = draw_random(rest, cfg.round0_coverage, self.rng)
        frames = [pool[i] for i in rand + extra]
        shares = {k: ("audit" if k < len(rand) else ("coverage" if cfg.strategy in ("loop", "coverage")
                                                      else "random")) for k in range(len(frames))}
        lab = self._label(frames, 0, shares, {})
        audit_frames = [lab[frame_id(pool[i])] for i in rand if frame_id(pool[i]) in lab]
        self.D = [lab[frame_id(a)] for a in frames if frame_id(a) in lab]
        # zero-shot errors per species: e0
        t0 = self.committee.predict(audit_frames)
        errs = [atom_errors(p, reference(a)) for p, a in zip(t0, audit_frames)]
        Z = np.concatenate([a.numbers for a in audit_frames]) if audit_frames else np.zeros(0, int)
        E = np.concatenate(errs) if errs else np.zeros(0)
        self.e0 = {int(z): float(np.sqrt(np.mean(E[Z == z] ** 2))) for z in np.unique(Z)}
        if self.student is None and cfg.strategy != "dft_only":
            tp = self.committee.predict(pool)
            frames0, w0 = training_set([], pool, tp, np.ones(len(pool)))
            self.student = self.student_trainer.fit(frames0, w0, self.preset)
        if self.student is not None and audit_frames:
            res = audit(audit_frames, self.student.predict(audit_frames), t0, n_boot=cfg.n_boot, rng=self.rng)
        else:
            res = AuditResult(len(audit_frames), 0, NAN, NAN, NAN)
        rec = RoundRecord(0, "dft", len(frames), len(self.D), res.e_SD, res.e_TD, res.e_ST,
                          bool(getattr(self.student, "validation_ok", True)), self.preset,
                          {"e0": self.e0, "audit": res.to_dict()})
        self.history.append(rec)
        info = self._update_teacher(0)
        info.update(self._update_student(pool, 0, escalate=False))
        self.events.append({"round": 0, "labelled": len(self.D), "test": len(self.test), **info})
        self.log(f"round 0: {len(self.D)} labels, zero-shot e_TD {res.e_TD.point * 1000:.1f} meV/A, "
                 f"e_SD {res.e_SD.point * 1000:.1f} meV/A")

    def _batch_size(self) -> tuple[str, int]:
        if self.cfg.fixed_batch is not None:
            return "dft", int(self.cfg.fixed_batch)
        if self.decision is None:
            return "dft", self.cfg.controller_config().batch_start
        if self.decision.action == "student":
            return "student", 0
        return "dft", int(self.decision.batch)

    def round(self, r: int) -> bool:
        """One round; returns False when the campaign stops."""
        cfg = self.cfg
        t_round = time.perf_counter()
        pool = [a for a in self.explorer(r, self.student) if frame_id(a) not in self.seen]
        kind, B = self._batch_size()
        remaining = max(0, cfg.label_cap - len(self.D))
        B = min(B, remaining)
        batch = Batch()
        est = None
        avail = list(range(len(pool)))
        if cfg.strategy in ("random", "dft_only"):
            batch.random = draw_random(avail, B, self.rng)
        elif cfg.strategy == "coverage":
            sel = Selector(self.features(pool), self.features(self.D), cfg.select)
            batch.coverage, batch.scores = sel.coverage(avail, B)
        else:
            est = self._estimate(pool)
            n_t, n_c, n_a = batch_shares(B, cfg.select, audit=cfg.audit)
            if kind == "student":
                n_t = n_c = 0
                n_a = min(cfg.select.min_audit, remaining) if cfg.audit else 0
            if not cfg.errmodel or self.coverage_instead:
                n_c, n_t = n_c + n_t, 0
            batch.audit = draw_audit(pool, avail, n_a, self.rng)
            taken = set(batch.audit)
            per: dict = {}
            for a, t in zip(pool, est["teacher"]):
                per.setdefault(a.info.get("stratum", "production"), []).append(t.energy / len(a))
            med = {s: float(np.median(v)) for s, v in per.items()}
            cand, rejected = [], 0
            for i in avail:
                if i in taken:
                    continue
                ok, _why = plausible(pool[i], est["teacher"][i], cfg.select, med.get(pool[i].info.get("stratum")))
                if ok:
                    cand.append(i)
                else:
                    rejected += 1
            sel = Selector(est["features"], self.features(self.D), cfg.select)
            batch.targeted, sc = sel.targeted(cand, n_t, est["e_hat"], pool)
            batch.scores.update(sc)
            picked = set(batch.targeted)
            batch.coverage, sc = sel.coverage([i for i in cand if i not in picked], n_c)
            batch.scores.update(sc)
        order = batch.all
        frames = [pool[i] for i in order]
        lab = self._label(frames, r, {k: batch.share_of(i) for k, i in enumerate(order)},
                          {k: batch.scores.get(i) for k, i in enumerate(order)})
        new = [lab[frame_id(pool[i])] for i in order if frame_id(pool[i]) in lab]
        info: dict = {"round": r, "kind": kind, "pool": len(pool), "asked": len(order), "labelled": len(new),
                      "shares": {k: len(getattr(batch, k)) for k in ("audit", "targeted", "coverage", "random")}}
        if est is not None:
            info["implausible"] = rejected
        # audit (before any model sees the new labels)
        res = AuditResult(0, 0, NAN, NAN, NAN)
        if est is not None:
            a_idx = [i for i in batch.audit if frame_id(pool[i]) in lab]
            a_frames = [lab[frame_id(pool[i])] for i in a_idx]
            if a_frames:
                t_a = [est["teacher"][i] for i in a_idx]
                s_a = self.student.predict(a_frames)
                res = audit(a_frames, s_a, t_a, n_boot=cfg.n_boot, rng=self.rng)
                if self.errmodel is not None:
                    real = [atom_errors(t, reference(a)) for t, a in zip(t_a, a_frames)]
                    raw = [est["raw"][i] for i in a_idx]
                    # the bound as it stood when the batch was picked, on frames it had not seen
                    info["coverage_of_bound"] = float(np.mean(np.concatenate(real)
                                                              <= self.errmodel.scale * np.concatenate(raw)))
                    q = conformal_factor(np.concatenate(real) / np.maximum(np.concatenate(raw), 1e-12),
                                         cfg.conformal_alpha)
                    if np.isfinite(q):
                        self.errmodel.scale = q
                    info["conformal_factor"] = q
            # the estimate's ranking against leverage alone, on every newly labelled frame of the round
            if self.errmodel is not None:
                n_idx = [i for i in order if frame_id(pool[i]) in lab]
                diag = diagnostics([est["raw"][i] for i in n_idx],
                                   [atom_errors(est["teacher"][i], reference(lab[frame_id(pool[i])])) for i in n_idx],
                                   [est["leverage"][i] for i in n_idx])
                info["diagnostic"] = diag
                if diag.get("better_than_leverage") is not None:
                    self.coverage_instead = not diag["better_than_leverage"]
        self.D.extend(new)
        rec = RoundRecord(r, kind, len(order), len(self.D), res.e_SD, res.e_TD, res.e_ST,
                          bool(getattr(self.student, "validation_ok", True)), self.preset,
                          {"audit": res.to_dict()})
        self.history.append(rec)
        go = True
        if cfg.strategy == "loop" and cfg.audit and cfg.fixed_batch is None:
            self.decision = decide(self.history, cfg.controller_config())
            info["decision"] = asdict(self.decision)
            if self.decision.action == "stop":
                self.stop_reason, self.limit = self.decision.reason, self.decision.limit
                go = False
        if len(self.D) >= cfg.label_cap and go:
            self.stop_reason, self.limit = f"label budget of {cfg.label_cap} spent", "budget"
            go = False
        if go:
            info.update(self._update_teacher(r))
            esc = bool(self.decision.escalate) if (self.decision is not None and kind == "student") else False
            info.update(self._update_student(pool, r, escalate=esc))
        elif self.evaluate is not None and cfg.fixed_batch is not None:
            info.update(self._update_teacher(r))
            info.update(self._update_student(pool, r, escalate=False))
        info["round_s"] = round(time.perf_counter() - t_round, 3)
        self.events.append(info)
        self.log(f"round {r}: {kind} batch {len(order)} -> {len(self.D)} labels; e_SD {res.e_SD.point * 1000:.1f} "
                 f"[{res.e_SD.lo * 1000:.1f}, {res.e_SD.hi * 1000:.1f}] e_TD {res.e_TD.point * 1000:.1f} "
                 f"e_ST {res.e_ST.point * 1000:.1f} meV/A" + (f"; {self.decision.action}: {self.decision.reason}"
                                                               if self.decision is not None else ""))
        return go

    def run(self) -> CampaignResult:
        self.round0()
        r = 1
        while r <= self.cfg.max_rounds:
            if not self.round(r):
                break
            r += 1
        else:
            self.stop_reason, self.limit = f"{self.cfg.max_rounds} rounds", "rounds"
        return CampaignResult(self.stop_reason, self.limit, len(self.D), len(self.test), self.failed, self.rejected,
                              self.preset, self.history, self.curve, self.events, self.student,
                              self.committee.teacher if self.committee else None)
