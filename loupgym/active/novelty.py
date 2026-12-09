"""Per-atom novelty against the labelled set (plan 5.4): leverage and cluster distance.

Wraps ``loupgym.distill.trigger_scores``: its ``fit`` on the labelled set's atoms and its ``scores`` on new
atoms, with the per-atom features of the foundation model as ``h``. The scores used here:

- ``leverage``: ``f^T (F^T F + ridge I)^-1 f`` over the labelled set's atoms (``llpr_h_hidden``; the hidden part
  is unused and zero);
- ``cluster``: the nearest of up to ``clusters`` sites per species, in units of that site's own 95th percentile
  (``cluster_h``);
- ``mahal``: one Mahalanobis distance per species (``mahal_h``).

Features are standardised by the labelled set's mean and spread before the fit, so the ridge is relative. An
atom of a species the labelled set does not have gets ``inf`` everywhere.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..distill import trigger_scores as ts

_HIDDEN = 16


def _frame(h: np.ndarray, z: np.ndarray, split: str = "train") -> dict:
    n = len(z)
    return {"split": split, "frame_id": "active", "h": h, "numbers": np.asarray(z, dtype=np.int64),
            "hidden": np.zeros((n, _HIDDEN)), "energy": np.zeros(n), "edge_index": np.zeros((2, 0), dtype=np.int64),
            "distance": np.zeros(0), "cutoff": 1.0, "cutoff_p": 5}


class Novelty:
    def __init__(self, clusters: int = 4, cluster_samples: int = 4096, ridge: float = 1e-6, seed: int = 0):
        self.options = dict(clusters=clusters, cluster_samples=cluster_samples, ridge=ridge, seed=seed)
        self.model = None
        self.mean = self.scale = None
        self.species: set[int] = set()
        self.n_atoms = 0

    def fit(self, features: Sequence[np.ndarray], numbers: Sequence[np.ndarray]) -> "Novelty":
        if not len(features):
            raise ValueError("novelty needs at least one labelled frame")
        H = np.concatenate([np.asarray(f, dtype=np.float64) for f in features])
        Z = np.concatenate([np.asarray(z) for z in numbers])
        self.mean = H.mean(axis=0)
        self.scale = np.maximum(H.std(axis=0), 1e-12 * max(1.0, float(np.abs(H).max())))
        X = (H - self.mean) / self.scale
        self.model = ts.fit([_frame(X, Z)], **self.options)
        self.species = {int(z) for z in np.unique(Z)}
        self.n_atoms = len(Z)
        return self

    def score(self, features: np.ndarray | Sequence[np.ndarray], numbers) -> dict[str, np.ndarray]:
        """Scores of every atom; ``features`` and ``numbers`` of one frame, or lists of frames (concatenated)."""
        if self.model is None:
            raise ValueError("fit the novelty model first")
        if isinstance(features, (list, tuple)):
            H = np.concatenate([np.asarray(f, dtype=np.float64) for f in features])
            Z = np.concatenate([np.asarray(z) for z in numbers])
        else:
            H, Z = np.asarray(features, dtype=np.float64), np.asarray(numbers)
        X = (H - self.mean) / self.scale
        out = {k: np.full(len(Z), np.inf) for k in ("leverage", "cluster", "mahal")}
        known = np.isin(Z, sorted(self.species))
        if known.any():
            raw = self.model.scores(_frame(X[known], Z[known], split="valid"))
            out["leverage"][known] = raw["llpr_h_hidden"]
            out["cluster"][known] = raw["cluster_h"]
            out["mahal"][known] = raw["mahal_h"]
        return out


def split_by_frame(values: np.ndarray, frames_atoms: Sequence[int]) -> list[np.ndarray]:
    """Cut a concatenated per-atom array back into frames of the given sizes."""
    edges = np.cumsum([0] + list(frames_atoms))
    return [values[edges[k]:edges[k + 1]] for k in range(len(frames_atoms))]
