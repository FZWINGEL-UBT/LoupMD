"""Routing and batch selection (plan 5.5).

Routes of a pool frame:

- **teacher label** for every plausible frame, at weight 1 while its predicted bound (the top-k atoms' RMS of
  ``e_hat``) is at most half the target, else ``1 / (1 + (e_hat / (target / 2))^2)``;
- **DFT candidate** if it passes the plausibility checks (``plausible``);
- **reject** otherwise: student or teacher holes, answered by contact frames and ZBL, not by DFT.

A round's DFT batch has three shares, 60/25/15 by default:

- **audit**: frames drawn uniformly from the production stratum (all of it, plausible or not), at least 16;
- **targeted**: greedy by frame value, the sum over the top-k atoms of stratum weight times ``e_hat^2``, divided
  by the frame's predicted DFT cost; after each pick every remaining atom's ``e_hat^2`` is discounted by the
  posterior variance update of a ridge model on the atom features (a rank-n update with the picked frame's
  atoms), so the batch does not pick the same environment twice;
- **coverage**: label-free, greedy by the largest posterior variance (leverage) of any atom, continuing the same
  posterior.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

from .errmodel import topk
from .frames import Prediction, stratum

DEFAULT_STRATUM_WEIGHTS = {"production": 1.0, "margin": 0.5, "contact": 0.5, "seed-aimd": 1.0}


@dataclass
class SelectConfig:
    shares: tuple[float, float, float] = (0.60, 0.25, 0.15)   # targeted, coverage, audit
    min_audit: int = 16
    topk_frac: float = 0.05
    topk_min: int = 4
    aggregate: str = "topk"                                    # or "mean" (an ablation)
    stratum_weights: dict = field(default_factory=lambda: dict(DEFAULT_STRATUM_WEIGHTS))
    ridge: float = 1.0                                         # posterior prior on standardised features
    candidate_atoms: int = 0                                   # atoms kept per frame for the greedy steps (0: all)
    covalent_factor: float = 0.72                              # plausibility: closest pair over covalent sum
    max_teacher_force: float = 25.0                            # eV/A
    energy_window_ev_atom: float = 1.0                         # teacher energy per atom about the stratum median
    well_ev: float = 0.5                                       # the contact generator's teacher-well rule


def batch_shares(batch: int, cfg: SelectConfig, *, audit: bool = True) -> tuple[int, int, int]:
    """(targeted, coverage, audit) frame counts of a batch of ``batch`` frames."""
    t, c, a = cfg.shares
    n_a = max(cfg.min_audit, int(round(a * batch))) if (audit and a > 0) else 0
    n_a = min(n_a, batch)
    rest = batch - n_a
    tc = t + c
    n_t = int(round(rest * t / tc)) if tc > 0 else 0
    return n_t, rest - n_t, n_a


def plausible(atoms: Atoms, teacher: Prediction | None, cfg: SelectConfig, stratum_median: float | None = None
              ) -> tuple[bool, str]:
    """Plausibility checks of a DFT candidate (plan 5.5); returns (ok, reason)."""
    if stratum(atoms) != "contact" and len(atoms) > 1:
        cut = 2.0 * float(covalent_radii[atoms.numbers].max())
        i, j, d = neighbor_list("ijd", atoms, cut)
        if len(d):
            ratio = d / (covalent_radii[atoms.numbers[i]] + covalent_radii[atoms.numbers[j]])
            if float(ratio.min()) < cfg.covalent_factor:
                return False, f"pair at {float(ratio.min()):.2f} of the covalent sum"
    if teacher is not None:
        fmax = float(np.linalg.norm(teacher.forces, axis=1).max()) if len(atoms) else 0.0
        if fmax > cfg.max_teacher_force:
            return False, f"teacher force {fmax:.1f} eV/A"
        if stratum_median is not None and abs(teacher.energy / len(atoms) - stratum_median) > cfg.energy_window_ev_atom:
            return False, "teacher energy outside the stratum's window"
        parent = atoms.info.get("parent_energy")
        if parent is not None and teacher.energy < float(parent) - cfg.well_ev:
            return False, "teacher well (more than 0.5 eV below its parent frame)"
    return True, ""


def teacher_weights(e_hat: Sequence[np.ndarray], target: float, cfg: SelectConfig) -> np.ndarray:
    """Soft weights of teacher labels: 1 while a frame's bound is at most target / 2."""
    half = 0.5 * float(target)
    out = np.ones(len(e_hat))
    for f, e in enumerate(e_hat):
        k = topk(len(e), cfg.topk_frac, cfg.topk_min)
        bound = float(np.sqrt(np.mean(np.sort(np.asarray(e) ** 2)[::-1][:k])))
        if bound > half:
            out[f] = 1.0 / (1.0 + (bound / half) ** 2)
    return out


class Posterior:
    """Posterior covariance of a ridge model on atom features: ``A = ridge I + sum f f^T`` over the labelled
    atoms. ``variance(F)`` is ``f^T A^-1 f`` per row; ``add(F)`` adds atoms (a Woodbury update)."""

    def __init__(self, labelled: np.ndarray | None, dim: int, ridge: float):
        A = ridge * np.eye(dim)
        if labelled is not None and len(labelled):
            A += labelled.T @ labelled
        self.Ainv = np.linalg.inv(A)

    def variance(self, F: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", F @ self.Ainv, F)

    def add(self, Fp: np.ndarray) -> None:
        AF = self.Ainv @ Fp.T
        M = np.eye(len(Fp)) + Fp @ AF
        self.Ainv -= AF @ np.linalg.solve(M, AF.T)


@dataclass
class Batch:
    targeted: list[int] = field(default_factory=list)
    coverage: list[int] = field(default_factory=list)
    audit: list[int] = field(default_factory=list)
    random: list[int] = field(default_factory=list)
    scores: dict = field(default_factory=dict)          # frame index -> value at its pick

    @property
    def all(self) -> list[int]:
        return self.audit + self.targeted + self.coverage + self.random

    def share_of(self, i: int) -> str:
        for name in ("audit", "targeted", "coverage", "random"):
            if i in getattr(self, name):
                return name
        return ""


class Selector:
    """Greedy targeted and coverage picks over one pool with one posterior (standardised features)."""

    def __init__(self, pool_features: Sequence[np.ndarray], labelled_features: Sequence[np.ndarray],
                 cfg: SelectConfig):
        self.cfg = cfg
        allf = list(labelled_features) + list(pool_features)
        H = np.concatenate(allf) if allf else np.zeros((0, 1))
        self.mean = H.mean(axis=0)
        self.scale = np.maximum(H.std(axis=0), 1e-12)
        self.pool = [(np.asarray(f) - self.mean) / self.scale for f in pool_features]
        lab = np.concatenate([(np.asarray(f) - self.mean) / self.scale for f in labelled_features]) \
            if len(labelled_features) else None
        self.post = Posterior(lab, H.shape[1], cfg.ridge)

    def _greedy(self, candidates, n, value_of, score_per_frame, discount):
        """Pick up to ``n`` frames of ``candidates`` one at a time by ``value_of(frame, scores, variances)`` of its
        candidate atoms (all atoms, or the top ``candidate_atoms`` by ``score_per_frame``); after each pick the
        posterior takes the picked frame's atoms, and with ``discount`` every candidate atom's score is scaled
        by its new over its old posterior variance."""
        picks, scores = [], {}
        cand = list(candidates)
        if n <= 0 or not cand:
            return picks, scores
        m = self.cfg.candidate_atoms
        rows, base, seg, start = [], [], [], 0
        for f in cand:
            s = np.asarray(score_per_frame[f], dtype=np.float64)
            idx = np.arange(len(s)) if (m <= 0 or m >= len(s)) else np.argsort(s)[::-1][:m]
            rows.append(self.pool[f][idx])
            base.append(s[idx])
            seg.append(np.arange(start, start + len(idx)))
            start += len(idx)
        Fc = np.concatenate(rows)
        cur = np.concatenate(base)
        v = self.post.variance(Fc)
        alive = np.ones(len(cand), dtype=bool)
        for _ in range(min(n, len(cand))):
            vals = np.array([value_of(f, cur[seg[k]], v[seg[k]]) if alive[k] else -np.inf
                             for k, f in enumerate(cand)])
            k = int(np.argmax(vals))
            if not np.isfinite(vals[k]):
                break
            f = cand[k]
            picks.append(f)
            scores[f] = float(vals[k])
            alive[k] = False
            Fp = self.pool[f]
            AF = self.post.Ainv @ Fp.T                       # (d, np)
            M = np.eye(len(Fp)) + Fp @ AF
            G = Fc @ AF                                      # (Nc, np)
            Minv = np.linalg.inv(M)
            GM = G @ Minv
            v_new = np.maximum(v - np.einsum("ij,ij->i", GM, G), 1e-300)
            if discount:
                cur = cur * (v_new / np.maximum(v, 1e-300))
            v = v_new
            self.post.Ainv -= AF @ Minv @ AF.T
        return picks, scores

    def targeted(self, candidates, n, e_hat: Sequence[np.ndarray], frames: Sequence[Atoms],
                 cost: Sequence[float] | None = None):
        cfg = self.cfg
        e2 = [np.asarray(e, dtype=np.float64) ** 2 for e in e_hat]

        def value(f, cur, _v):
            w = cfg.stratum_weights.get(stratum(frames[f]), 1.0)
            c = 1.0 if cost is None else float(cost[f])
            if cfg.aggregate == "mean":
                return w * float(np.mean(cur)) / c
            k = topk(len(frames[f]), cfg.topk_frac, cfg.topk_min)
            return w * float(np.sort(cur)[::-1][:k].sum()) / c

        return self._greedy(candidates, n, value, e2, discount=True)

    def coverage(self, candidates, n):
        lev = {f: self.post.variance(self.pool[f]) for f in candidates}

        def value(f, _cur, v):
            return float(v.max())

        return self._greedy(candidates, n, value, lev, discount=False)


def draw_audit(frames: Sequence[Atoms], available: Sequence[int], n: int, rng: np.random.Generator) -> list[int]:
    """``n`` frames drawn uniformly, without replacement, from the production frames among ``available``."""
    prod = [i for i in available if stratum(frames[i]) == "production"]
    if n <= 0 or not prod:
        return []
    return sorted(int(i) for i in rng.choice(prod, size=min(n, len(prod)), replace=False))


def draw_random(available: Sequence[int], n: int, rng: np.random.Generator) -> list[int]:
    avail = list(available)
    if n <= 0 or not avail:
        return []
    return sorted(int(i) for i in rng.choice(avail, size=min(n, len(avail)), replace=False))
