"""The replay benchmark (plan 6) on the synthetic twin.

Arms, each a ``loop.Campaign`` over the same labelled pool (labels revealed on request, ``ReplayLabeller``):

- **S0** random frames, the student trained on DFT alone;
- **S1** random frames, teacher fine-tuned, student distilled (the plain baseline);
- **S2** label-free coverage (greedy largest posterior variance, one ranking continued round by round);
- **S3** the loop (audit, targeted and coverage shares, committee, error model, soft weights);
- ablations of S3: ``S3-no-errmodel`` (the targeted share goes to coverage), ``S3-no-committee`` (no spread
  term), ``S3-mean`` (frame value by the mean, not the top-k atoms), ``S3-hard`` (every teacher label at weight
  1), ``S3-no-audit`` (no random share: the selection's gain alone, without the stop rule's price).

Every arm takes a fixed batch per round up to the same label cap, and after each round the student's force RMSE
against the truth on a large independent production set (``eval``) is one point of its learning curve.
``B*(tau)`` is the number of labels at which a curve first reaches ``tau`` (interpolated in log error between
rounds); the DFT saving factor ``DSF(tau) = B*_S1 / B*_S3`` (and against S0) is given per seed and as a
geometric mean over seeds with a bootstrap interval.

The stop-rule check runs S3 with the controller (batches from 32, doubling while the gain holds, student-only
rounds, preset escalation) to a target and records where it stopped and the true error of the delivered student.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .explore import PoolExplorer
from .frames import atom_errors, force_rmse, frame_hash
from .labellers import ReplayLabeller
from .loop import Campaign, LoopConfig
from .protocol import Protocol
from .select import SelectConfig
from .twin import TwinStudentTrainer, TwinTeacherTrainer, World, WorldConfig

ARMS: dict[str, dict] = {
    "S0": {"strategy": "dft_only"},
    "S1": {"strategy": "random"},
    "S2": {"strategy": "coverage"},
    "S3": {"strategy": "loop"},
    "S3-no-errmodel": {"strategy": "loop", "errmodel": False},
    "S3-no-committee": {"strategy": "loop", "committee": False},
    "S3-mean": {"strategy": "loop", "select": {"aggregate": "mean"}},
    "S3-hard": {"strategy": "loop", "soft_weights": False},
    "S3-no-audit": {"strategy": "loop", "audit": False},
}
TWIN_PROTOCOL = Protocol(code="replay", xc="pbe", name="synthetic twin (EAM truth)")


@dataclass
class BenchConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
    arms: tuple[str, ...] = ("S0", "S1", "S2", "S3")
    batch: int = 64
    label_cap: int = 448
    preset: str = "fast50"
    taus: tuple[float, ...] = ()               # eV/A; empty: from the curves (see ``default_taus``)
    stop_target: float | None = None           # eV/A; None: no stop-rule run
    stop_cap: int = 600
    world: dict = field(default_factory=dict)  # WorldConfig fields
    n_boot: int = 2000


def twin_campaign(world: World, cfg: LoopConfig, *, log: Callable | None = None) -> Campaign:
    """A campaign over the twin's pool with labels revealed from its truth and the eval-set error as curve."""
    idx = world.index["pool"] + world.index["test"]
    labeller = ReplayLabeller(TWIN_PROTOCOL, {frame_hash(world.frames[k]): world.truth_prediction(k) for k in idx})
    eval_frames = world.subset("eval")
    eval_ref = [world.truth_prediction(int(a.info["twin_index"])) for a in eval_frames]

    def evaluate(student) -> float:
        return force_rmse([atom_errors(p, r) for p, r in zip(student.predict(eval_frames), eval_ref)])

    return Campaign(cfg, labeller=labeller, teacher_trainer=TwinTeacherTrainer(world),
                    student_trainer=TwinStudentTrainer(world), features=world.features,
                    explorer=PoolExplorer(world.subset("pool")), frozen_test=world.subset("test"),
                    evaluate=evaluate, log=log)


def arm_config(name: str, *, seed: int, batch: int | None, label_cap: int, preset: str, target: float = 0.015,
               **kw) -> LoopConfig:
    spec = dict(ARMS[name])
    sel = spec.pop("select", None)
    cfg = LoopConfig(seed=seed, fixed_batch=batch, label_cap=label_cap, preset=preset, target=target,
                     escalate=batch is None, **spec, **kw)
    if sel:
        cfg.select = replace(cfg.select, **sel)
    if batch is not None:
        # equal first rounds: the arms differ in what they pick, not in how many labels round 0 takes; the audit
        # share keeps its 15% of a small fixed batch (the controller's batches start at 32 with 16 audit frames)
        cfg.round0_random = cfg.round0_coverage = batch // 2
        cfg.select = replace(cfg.select, min_audit=max(2, int(round(cfg.select.shares[2] * batch))))
    return cfg


def labels_to_reach(curve: Sequence[dict], tau: float) -> float:
    """``B*(tau)``: the labels at which the curve first reaches ``tau``, interpolated in log error between the
    round before and the round that reached it; ``inf`` if it never does."""
    prev = None
    for c in curve:
        e, n = float(c["eval"]), float(c["labels"])
        if e <= tau:
            if prev is None or prev[1] <= e:
                return n
            n0, e0 = prev
            return n0 + (n - n0) * (math.log(e0) - math.log(tau)) / (math.log(e0) - math.log(e))
        prev = (n, e)
    return float("inf")


def default_taus(curves: dict[str, list[list[dict]]]) -> tuple[float, ...]:
    """Three targets every seed of S1 reaches: S1's worst final error times 1.25, 1.1 and 1.0."""
    finals = [c[-1]["eval"] for c in curves.get("S1", []) if c]
    if not finals:
        return ()
    top = max(finals)
    return tuple(round(top * f, 6) for f in (1.25, 1.1, 1.0))


def geo_interval(ratios: Sequence[float], *, n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> dict:
    """Geometric mean of finite positive ``ratios`` with a percentile bootstrap over them."""
    r = np.array([x for x in ratios if np.isfinite(x) and x > 0], dtype=np.float64)
    if not len(r):
        return {"n": 0, "geo_mean": None, "lo": None, "hi": None}
    lr = np.log(r)
    rng = np.random.default_rng(seed)
    boot = lr[rng.integers(0, len(lr), size=(n_boot, len(lr)))].mean(axis=1)
    a = (1.0 - level) / 2.0
    return {"n": int(len(r)), "geo_mean": float(np.exp(lr.mean())), "lo": float(np.exp(np.quantile(boot, a))),
            "hi": float(np.exp(np.quantile(boot, 1.0 - a))), "min": float(r.min()), "max": float(r.max())}


def _dsf(b_ref: float, b_new: float, cap: int) -> tuple[float, str]:
    if not np.isfinite(b_new):
        return float("nan"), "loop never reached"
    if not np.isfinite(b_ref):
        return cap / b_new, "lower bound (reference never reached)"
    return b_ref / b_new, ""


def run_bench(cfg: BenchConfig, out_dir: str | Path | None = None, *, log: Callable | None = None) -> dict:
    log = log or (lambda msg: None)
    out = Path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    curves: dict[str, list[list[dict]]] = {a: [] for a in cfg.arms}
    runs: list[dict] = []
    stops: list[dict] = []
    t_all = time.perf_counter()
    for seed in cfg.seeds:
        t0 = time.perf_counter()
        world = World(WorldConfig(**{**cfg.world, "seed": seed}))
        log(f"seed {seed}: world of {len(world.frames)} frames in {time.perf_counter() - t0:.1f} s")
        for arm in cfg.arms:
            t1 = time.perf_counter()
            lc = arm_config(arm, seed=seed, batch=cfg.batch, label_cap=cfg.label_cap, preset=cfg.preset)
            res = twin_campaign(world, lc).run()
            curves[arm].append(res.curve)
            runs.append({"seed": seed, "arm": arm, "labels": res.labels, "curve": res.curve,
                         "seconds": round(time.perf_counter() - t1, 2), "events": res.events})
            log(f"  {arm}: " + " ".join(f"{c['labels']}:{c['eval'] * 1000:.1f}" for c in res.curve)
                + f"  ({time.perf_counter() - t1:.1f} s)")
        if cfg.stop_target is not None:
            t1 = time.perf_counter()
            lc = arm_config("S3", seed=seed, batch=None, label_cap=cfg.stop_cap, preset=cfg.preset,
                            target=cfg.stop_target)
            camp = twin_campaign(world, lc)
            res = camp.run()
            true_err = camp.evaluate(res.student)
            last = res.history[-1]
            row = {"seed": seed, "target": cfg.stop_target, "stop": res.stop, "limit": res.limit,
                   "labels": res.labels, "rounds": len(res.history) - 1, "preset": res.preset,
                   "true_e_SD": true_err, "audit_e_SD": last.e_SD.point, "audit_e_SD_hi": last.e_SD.hi,
                   "correct": (res.limit != "target") or (true_err <= cfg.stop_target),
                   "coverage_of_bound": [e.get("coverage_of_bound") for e in res.events
                                         if e.get("coverage_of_bound") is not None],
                   "spearman": [e["diagnostic"].get("spearman") for e in res.events if "diagnostic" in e],
                   "spearman_leverage": [e["diagnostic"].get("spearman_leverage") for e in res.events
                                         if "diagnostic" in e],
                   "kinds": [r.kind for r in res.history], "batches": [r.batch for r in res.history],
                   "seconds": round(time.perf_counter() - t1, 2)}
            stops.append(row)
            log(f"  stop run: {res.stop} ({res.limit}) at {res.labels} labels, true e_SD {true_err * 1000:.2f} "
                f"meV/A, audit {last.e_SD.point * 1000:.2f} [hi {last.e_SD.hi * 1000:.2f}]")
    taus = tuple(cfg.taus) or default_taus(curves)
    table = {}
    for tau in taus:
        row = {}
        b = {arm: [labels_to_reach(c, tau) for c in curves[arm]] for arm in cfg.arms}
        row["B*"] = {arm: b[arm] for arm in cfg.arms}
        for ref in ("S1", "S0"):
            if ref not in b:
                continue
            for arm in cfg.arms:
                if arm == ref or not arm.startswith(("S2", "S3")):
                    continue
                pairs = [_dsf(x, y, cfg.label_cap) for x, y in zip(b[ref], b[arm])]
                row[f"DSF {arm} vs {ref}"] = {"per_seed": [p[0] for p in pairs], "notes": [p[1] for p in pairs],
                                              **geo_interval([p[0] for p in pairs], n_boot=cfg.n_boot)}
        table[f"{tau:.6f}"] = row
    finals = {arm: [c[-1]["eval"] if c else None for c in curves[arm]] for arm in cfg.arms}
    result = {"config": asdict(cfg), "taus": list(taus), "table": table, "final_eval": finals, "stops": stops,
              "seconds": round(time.perf_counter() - t_all, 1)}
    if out:
        (out / "bench.json").write_text(json.dumps(result, indent=1, default=float))
        (out / "runs.json").write_text(json.dumps(runs, indent=1, default=float))
        (out / "bench.md").write_text(markdown(result))
    return result


def _fmt(x, scale=1.0, digits=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x * scale:.{digits}f}"


def markdown(result: dict) -> str:
    cfg = result["config"]
    arms = cfg["arms"]
    lines = [f"Replay benchmark on the synthetic twin: seeds {list(cfg['seeds'])}, batch {cfg['batch']}, "
             f"cap {cfg['label_cap']}, preset {cfg['preset']} ({result['seconds']} s).", "",
             "Final eval force RMSE (meV/A), per seed:", "", "| arm | " + " | ".join(str(s) for s in cfg["seeds"])
             + " |", "|---|" + "---|" * len(cfg["seeds"])]
    for arm in arms:
        lines.append(f"| {arm} | " + " | ".join(_fmt(x, 1000) for x in result["final_eval"][arm]) + " |")
    for tau, row in result["table"].items():
        lines += ["", f"tau = {float(tau) * 1000:.2f} meV/A", "", "| arm | B* per seed |", "|---|---|"]
        for arm in arms:
            lines.append(f"| {arm} | " + ", ".join(_fmt(x, 1, 0) for x in row["B*"][arm]) + " |")
        lines += ["", "| DSF | geo mean | 95% interval | seeds |", "|---|---|---|---|"]
        for k, v in row.items():
            if k.startswith("DSF"):
                lines.append(f"| {k} | {_fmt(v['geo_mean'], 1, 2)} | {_fmt(v['lo'], 1, 2)}-{_fmt(v['hi'], 1, 2)} "
                             f"| {v['n']} |")
    if result["stops"]:
        lines += ["", "Stop rule (S3 with the controller); bound coverage: the share of audit atoms within the error "
                  "model's 90% bound, in the first audited round (uncalibrated) and on average after it:", "",
                  "| seed | stop | labels | preset | true e_SD | audit e_SD [hi] | correct | coverage first / later |",
                  "|---|---|---|---|---|---|---|---|"]
        for s in result["stops"]:
            cov = s["coverage_of_bound"]
            later = float(np.mean(cov[1:])) if len(cov) > 1 else None
            lines.append(f"| {s['seed']} | {s['limit']} | {s['labels']} | {s['preset']} | "
                         f"{_fmt(s['true_e_SD'], 1000, 2)} | {_fmt(s['audit_e_SD'], 1000, 2)} "
                         f"[{_fmt(s['audit_e_SD_hi'], 1000, 2)}] | {s['correct']} | "
                         f"{_fmt(cov[0] if cov else None, 1, 2)} / {_fmt(later, 1, 2)} |")
    return "\n".join(lines) + "\n"
