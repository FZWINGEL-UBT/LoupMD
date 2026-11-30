"""Errors against DFT on random frames, with intervals (plan 3 and 5.8).

The audit share is drawn uniformly from a round's production pool and labelled before any model sees it, so its
errors are unbiased for the current student (S) and teacher (T) against DFT (D): e_SD, e_TD and e_ST (student
against teacher). Intervals come from a block bootstrap over trajectories, since frames of one trajectory are
correlated. The upper end (``hi``) is a one-sided 95% bound; the stop rule uses it.

``conformal_factor`` is split-conformal calibration of the error model on the same random frames.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np
from ase import Atoms

from .frames import Prediction, atom_errors, reference, stratum, trajectory


@dataclass
class Interval:
    point: float
    lo: float
    hi: float

    def to_dict(self):
        return asdict(self)


def rmse_interval(errors: Sequence[np.ndarray], blocks: Sequence[str], *, n_boot: int = 2000, level: float = 0.95,
                  rng: np.random.Generator | None = None) -> Interval:
    """RMSE over all atoms of ``errors`` (one array per frame) with one-sided bounds at ``level`` from a studentized
    block bootstrap: blocks are drawn with replacement, each bringing all its frames.

    The mean square error is a ratio over blocks, ``R = sum S_b / sum N_b``, with the linearised standard error
    ``se = sqrt(n / (n - 1) sum (S_b - R N_b)^2) / sum N_b``. Each resample gives ``t* = (R* - R) / se*``, and
    ``hi^2 = R - q_(1 - level)(t*) se``, ``lo^2 = R - q_level(t*) se``. The plain percentile bootstrap missed the
    truth from above in 12-18% of draws at 6-24 blocks (nominal 5%); the studentized one in 6-9%, and the two
    rounds running of the stop rule in at most 1.1% (simulated, 1,000 pairs per case; tests/cpu)."""
    if not len(errors):
        nan = float("nan")
        return Interval(nan, nan, nan)
    rng = rng or np.random.default_rng(0)
    sq = np.array([float(np.sum(np.asarray(e, dtype=np.float64) ** 2)) for e in errors])
    cnt = np.array([len(e) for e in errors], dtype=np.float64)
    keys = sorted(set(blocks))
    bi = np.array([keys.index(b) for b in blocks])
    bsq = np.bincount(bi, weights=sq, minlength=len(keys))
    bcnt = np.bincount(bi, weights=cnt, minlength=len(keys))
    n = len(keys)
    R = bsq.sum() / bcnt.sum()
    point = math.sqrt(R)
    if n < 2:
        return Interval(point, point, float("inf"))
    se = math.sqrt(n / (n - 1) * float(np.sum((bsq - R * bcnt) ** 2))) / bcnt.sum()
    if se == 0.0:
        return Interval(point, point, point)
    draws = rng.integers(0, n, size=(n_boot, n))
    S, C = bsq[draws], bcnt[draws]
    Rs = S.sum(axis=1) / C.sum(axis=1)
    ses = np.sqrt(n / (n - 1) * np.sum((S - Rs[:, None] * C) ** 2, axis=1)) / C.sum(axis=1)
    ok = ses > 0
    if not ok.any():
        return Interval(point, point, float("inf"))
    t = (Rs[ok] - R) / ses[ok]
    hi2 = R - float(np.quantile(t, 1.0 - level)) * se
    lo2 = R - float(np.quantile(t, level)) * se
    return Interval(point, math.sqrt(max(lo2, 0.0)), math.sqrt(max(hi2, R)))


@dataclass
class AuditResult:
    frames: int
    blocks: int
    e_SD: Interval
    e_TD: Interval
    e_ST: Interval
    per_species: dict = field(default_factory=dict)   # z -> {"SD": rmse, "TD": ..., "ST": ...}
    per_stratum: dict = field(default_factory=dict)
    p999: dict = field(default_factory=dict)           # 99.9th percentile of per-atom errors
    energy_mev_atom: dict = field(default_factory=dict)

    def to_dict(self):
        d = asdict(self)
        d["per_species"] = {str(k): v for k, v in self.per_species.items()}
        return d


def audit(frames: Sequence[Atoms], student: Sequence[Prediction], teacher: Sequence[Prediction], *,
          n_boot: int = 2000, rng: np.random.Generator | None = None) -> AuditResult:
    """Errors of ``student`` and ``teacher`` against the frames' labels (``REF_*``) and against each other."""
    rng = rng or np.random.default_rng(0)
    ref = [reference(a) for a in frames]
    blocks = [trajectory(a) for a in frames]
    pairs = {"SD": (student, ref), "TD": (teacher, ref), "ST": (student, teacher)}
    errs = {k: [atom_errors(x, y) for x, y in zip(*v)] for k, v in pairs.items()}
    iv = {k: rmse_interval(errs[k], blocks, n_boot=n_boot, rng=rng) for k in errs}
    per_species: dict = defaultdict(dict)
    per_stratum: dict = defaultdict(dict)
    Z = np.concatenate([a.numbers for a in frames]) if len(frames) else np.zeros(0, int)
    strata = [stratum(a) for a in frames]
    p999, emev = {}, {}
    for k, e in errs.items():
        flat = np.concatenate(e) if e else np.zeros(0)
        for z in np.unique(Z):
            sel = flat[Z == z]
            per_species[int(z)][k] = float(np.sqrt(np.mean(sel ** 2))) if sel.size else float("nan")
        for s in sorted(set(strata)):
            sel = [x for x, t in zip(e, strata) if t == s]
            per_stratum[s][k] = float(np.sqrt(np.mean(np.concatenate(sel) ** 2)))
        p999[k] = float(np.quantile(flat, 0.999)) if flat.size else float("nan")
        a_, b_ = pairs[k]
        de = [(x.energy - y.energy) / len(f) for x, y, f in zip(a_, b_, frames)]
        emev[k] = float(1000.0 * np.sqrt(np.mean(np.square(de)))) if de else float("nan")
    return AuditResult(len(frames), len(set(blocks)), iv["SD"], iv["TD"], iv["ST"], dict(per_species),
                       dict(per_stratum), p999, emev)


def conformal_factor(ratios: Sequence[float], alpha: float = 0.1) -> float:
    """Split-conformal factor q: for a new exchangeable ratio r, P(r <= q) >= 1 - alpha. ``ratios`` are realised
    over predicted errors on random calibration frames. ``inf`` when there are too few to state the rate."""
    r = np.sort(np.asarray(ratios, dtype=np.float64))
    n = len(r)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    return float(r[k - 1]) if 1 <= k <= n else float("inf")


def coverage(errors: Sequence[np.ndarray], bounds: Sequence[np.ndarray]) -> float:
    """The share of atoms whose error is within its bound."""
    e = np.concatenate([np.asarray(x) for x in errors])
    b = np.concatenate([np.asarray(x) for x in bounds])
    return float(np.mean(e <= b)) if e.size else float("nan")
