"""Predicting where the teacher is wrong (plan 5.4), version 1.

Per atom, ``e_hat^2 = a^2 spread^2 + b^2 min(1, c leverage) e0^2``, times a calibration factor:

- ``spread``: the committee's force spread at the atom (RMS over members of the deviation from their mean, per
  component);
- ``leverage``: the atom's leverage against the labelled set (``novelty``);
- ``e0``: the zero-shot teacher's per-species force RMSE (per component) from round 0's random frames. The second
  term returns an atom far from the labelled set to the zero-shot error even when every member agrees.

``a, b, c`` are fitted on out-of-fold errors: every labelled frame was held out of one fold member, so its true
error under that member is known without new labels. The fit maximises the likelihood of the per-atom errors
under ``|dF|^2 ~ e_hat^2 chi^2_3`` (an isotropic Gaussian error per component). ``scale`` is set from random
audit frames only (split conformal, ``audit.conformal_factor``), so that the stated bound holds at the stated
rate on the student's own distribution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

_FLOOR = 1e-12


@dataclass
class ErrorModel:
    a: float = 1.0
    b: float = 1.0
    c: float = 1.0
    e0: dict = field(default_factory=dict)     # atomic number -> zero-shot force RMSE (eV/A, per component)
    scale: float = 1.0
    use_spread: bool = True
    use_leverage: bool = True

    def _e0(self, numbers) -> np.ndarray:
        default = max(self.e0.values()) if self.e0 else 0.0
        return np.array([float(self.e0.get(int(z), default)) for z in np.asarray(numbers)])

    def raw(self, spread, leverage, numbers) -> np.ndarray:
        """The uncalibrated estimate (``scale`` = 1)."""
        spread = np.asarray(spread, dtype=np.float64)
        lev = np.minimum(1.0, self.c * np.nan_to_num(np.asarray(leverage, dtype=np.float64), posinf=1e300))
        v = np.zeros_like(spread)
        if self.use_spread:
            v = v + self.a ** 2 * spread ** 2
        if self.use_leverage:
            v = v + self.b ** 2 * lev * self._e0(numbers) ** 2
        return np.sqrt(np.maximum(v, 0.0))

    def predict(self, spread, leverage, numbers) -> np.ndarray:
        return self.scale * self.raw(spread, leverage, numbers)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["e0"] = {str(k): v for k, v in self.e0.items()}
        return d

    @classmethod
    def fit(cls, spread, leverage, numbers, errors, e0: Mapping, *, use_spread: bool = True,
            use_leverage: bool = True) -> "ErrorModel":
        """Maximum-likelihood ``a, b, c`` on per-atom out-of-fold errors (``frames.atom_errors`` form)."""
        s = np.asarray(spread, dtype=np.float64)
        lev = np.nan_to_num(np.asarray(leverage, dtype=np.float64), posinf=1e300)
        e = np.asarray(errors, dtype=np.float64)
        m = cls(e0={int(k): float(v) for k, v in e0.items()}, use_spread=use_spread, use_leverage=use_leverage)
        if not len(e):
            return m
        e0v = m._e0(numbers)
        e2 = e * e

        def nll(theta):
            a, b, c = np.exp(theta)
            v = np.full_like(e, _FLOOR)
            if use_spread:
                v = v + a * a * s * s
            if use_leverage:
                v = v + b * b * np.minimum(1.0, c * lev) * e0v * e0v
            return float(np.mean(np.log(v) + e2 / v))

        best = None
        lev_med = float(np.median(lev[np.isfinite(lev)])) if np.isfinite(lev).any() else 1.0
        for c0 in (0.3 / max(lev_med, 1e-12), 3.0 / max(lev_med, 1e-12), 30.0 / max(lev_med, 1e-12)):
            for a0 in (0.5, 2.0):
                x0 = np.log([a0, 0.5, c0])
                r = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 4000})
                if best is None or r.fun < best.fun:
                    best = r
        m.a, m.b, m.c = (float(x) for x in np.exp(best.x))
        if not use_spread:
            m.a = 0.0
        if not use_leverage:
            m.b = 0.0
        return m


def frame_score(e_hat: np.ndarray, k: int) -> float:
    """Sum of the largest ``k`` per-atom squared estimates (the frame's value before weights and cost)."""
    e2 = np.sort(np.asarray(e_hat, dtype=np.float64) ** 2)[::-1]
    return float(e2[:k].sum())


def topk(n_atoms: int, frac: float = 0.05, k_min: int = 4) -> int:
    return int(min(n_atoms, max(k_min, round(frac * n_atoms))))


def diagnostics(predicted: Sequence[np.ndarray], realised: Sequence[np.ndarray], leverage: Sequence[np.ndarray],
                *, frac: float = 0.05, k_min: int = 4, top: float = 0.25) -> dict:
    """How well the estimate ranks frames by their realised error, against leverage alone (plan 5.4): Spearman's
    rank correlation of frame scores (top-k atoms), and the precision of the top quarter of each ranking for the
    top quarter of realised errors."""
    n = len(realised)
    if n < 4:
        return {"frames": n, "spearman": None, "spearman_leverage": None, "better_than_leverage": None}
    sp = np.array([frame_score(p, topk(len(p), frac, k_min)) for p in predicted])
    lv = np.array([frame_score(np.sqrt(np.nan_to_num(l, posinf=1e300)), topk(len(l), frac, k_min))
                   for l in leverage])
    rl = np.array([frame_score(r, topk(len(r), frac, k_min)) for r in realised])
    q = max(1, int(round(top * n)))
    worst = set(np.argsort(rl)[::-1][:q])

    def precision(score):
        return len(worst & set(np.argsort(score)[::-1][:q])) / q

    rho = spearmanr(sp, rl).statistic
    rho_l = spearmanr(lv, rl).statistic
    out = {"frames": n, "spearman": float(rho), "spearman_leverage": float(rho_l),
           "precision": precision(sp), "precision_leverage": precision(lv)}
    out["better_than_leverage"] = bool(np.nan_to_num(rho, nan=-1.0) > np.nan_to_num(rho_l, nan=-1.0))
    return out
