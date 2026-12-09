"""Frames of the loop: identity, tags, predictions, per-atom force errors.

A frame is an ASE ``Atoms`` with tags in ``info``:

- ``frame_id``: ``frame_hash`` of the geometry (species, positions, cell, periodicity);
- ``trajectory_id``: the trajectory (or other block) it came from; folds and bootstrap blocks follow it;
- ``stratum``: ``production``, ``margin``, ``contact`` or ``seed-aimd`` (plan section 3);
- ``condition``: a label of the sampling condition (temperature, strain), for blocked folds;
- ``time``: its index along the trajectory (labels of one trajectory go in time order for warm restarts).

Labels use the names of ``loupgym.data``: ``REF_energy`` (eV), ``REF_forces`` (eV/A), ``REF_stress`` (3x3, eV/A^3,
ASE's sign) and ``distill_weight``.

Force errors are given per atom as ``|dF_i| / sqrt(3)``, so that the root mean square over atoms is the usual force
RMSE per Cartesian component.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from ase import Atoms

STRATA = ("production", "margin", "contact", "seed-aimd")
SQRT3 = float(np.sqrt(3.0))


def _canonical(x, decimals: int) -> bytes:
    # + 0.0 turns -0.0 into 0.0, so that a sign of zero does not change the hash
    return (np.round(np.asarray(x, dtype=np.float64), decimals) + 0.0).tobytes()


def frame_hash(atoms: Atoms) -> str:
    """SHA-256 of the species, positions (to 1e-6 A), cell (to 1e-6 A) and periodicity."""
    h = hashlib.sha256()
    h.update(np.asarray(atoms.numbers, dtype=np.int64).tobytes())
    h.update(_canonical(atoms.positions, 6))
    h.update(_canonical(atoms.cell.array, 6))
    h.update(np.asarray(atoms.pbc, dtype=bool).tobytes())
    return h.hexdigest()


def tag(atoms: Atoms, *, trajectory_id: str, stratum: str = "production", condition: str = "",
        time: int = 0) -> Atoms:
    """Tag ``atoms`` in place (and return it): ``frame_id`` and the sampling tags. An empty ``condition`` is left
    out: ASE's extxyz reader takes ``condition= time=3`` for the condition ``"time=3"`` and loses the time."""
    if stratum not in STRATA:
        raise ValueError(f"stratum {stratum!r}: expected one of {STRATA}")
    if not str(trajectory_id):
        raise ValueError("trajectory_id: expected a non-empty name")
    atoms.info["frame_id"] = frame_hash(atoms)
    atoms.info["trajectory_id"] = str(trajectory_id)
    atoms.info["stratum"] = stratum
    if str(condition):
        atoms.info["condition"] = str(condition)
    else:
        atoms.info.pop("condition", None)
    atoms.info["time"] = int(time)
    return atoms


def frame_id(atoms: Atoms) -> str:
    """The frame's identity: its ``frame_id`` tag, else its hash. Records, jobs and the store key frames by this.
    The tag survives a file round trip where the hash need not: extxyz writes positions to 8 decimals, and a
    coordinate within 5e-9 A of a rounding boundary of the hash's 1e-6 A grid hashes differently afterwards
    (23 of 50 rattled 32-atom cells on 30 Nov 2026). Tag again after moving atoms."""
    fid = atoms.info.get("frame_id")
    return str(fid) if fid else frame_hash(atoms)


def stratum(atoms: Atoms) -> str:
    return str(atoms.info.get("stratum", "production"))


def trajectory(atoms: Atoms) -> str:
    return str(atoms.info.get("trajectory_id", frame_id(atoms)))


@dataclass
class Prediction:
    """A model's answer for one frame: energy (eV), forces (n, 3; eV/A), stress (3x3, eV/A^3) or None."""

    energy: float
    forces: np.ndarray
    stress: np.ndarray | None = None


def reference(atoms: Atoms) -> Prediction:
    """The frame's labels (``REF_*``) as a ``Prediction``."""
    s = atoms.info.get("REF_stress")
    return Prediction(float(atoms.info["REF_energy"]), np.asarray(atoms.arrays["REF_forces"], dtype=np.float64),
                      None if s is None else np.asarray(s, dtype=np.float64).reshape(3, 3))


def with_labels(atoms: Atoms, pred: Prediction, *, weight: float | None = None) -> Atoms:
    """A copy of ``atoms`` labelled with ``pred`` (``REF_*``); ``weight`` sets ``distill_weight``."""
    out = atoms.copy()
    out.calc = None
    out.info["REF_energy"] = float(pred.energy)
    out.arrays["REF_forces"] = np.asarray(pred.forces, dtype=np.float64).copy()
    if pred.stress is not None and all(bool(p) for p in out.pbc):
        out.info["REF_stress"] = np.asarray(pred.stress, dtype=np.float64).reshape(3, 3).copy()
    else:
        out.info.pop("REF_stress", None)
    if weight is not None:
        out.info["distill_weight"] = float(weight)
    return out


def atom_errors(a: Prediction, b: Prediction) -> np.ndarray:
    """Per-atom force error ``|F_a - F_b| / sqrt(3)`` (eV/A)."""
    d = np.asarray(a.forces, dtype=np.float64) - np.asarray(b.forces, dtype=np.float64)
    return np.linalg.norm(d, axis=1) / SQRT3


def errors_between(a: Sequence[Prediction], b: Sequence[Prediction]) -> list[np.ndarray]:
    if len(a) != len(b):
        raise ValueError(f"{len(a)} against {len(b)} predictions")
    return [atom_errors(x, y) for x, y in zip(a, b)]


def force_rmse(errors: Sequence[np.ndarray]) -> float:
    """Force RMSE per component (eV/A) over all atoms of ``errors`` (per-atom errors as ``atom_errors`` gives)."""
    if not len(errors):
        return float("nan")
    e = np.concatenate([np.asarray(x, dtype=np.float64) for x in errors])
    return float(np.sqrt(np.mean(e * e))) if e.size else float("nan")
