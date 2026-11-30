"""Student updates (plan 5.7).

Training data of a round: every DFT frame (weight 3 by default), the teacher-labelled pool frames at their soft
weights (``select.teacher_weights``), and the harvest: the pool frames where the student is furthest from the
teacher, once more. ``training_set`` assembles them; a trainer's ``fit(frames, weights, preset)`` trains.

``DistillStudentTrainer`` is the real back end: ``loupgym.distill.auto_distill`` with the DFT frames as
``dft_data`` and the teacher-labelled frames as ``md_data`` with their weights (``md_weight_key``), at a speed
preset (``fast50`` first). Dispersion: when the protocol has D3, the DFT records keep its part apart; the student
is trained on the labels without it and the bundle gets the built-in term (``dispersion="d3bj"``), the
``labels_have_d3=False`` case of ``transform_labels_for_d3``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms

from .frames import Prediction, atom_errors, with_labels

WEIGHT_KEY = "al_weight"


def training_set(dft: Sequence[Atoms], pool: Sequence[Atoms], teacher: Sequence[Prediction],
                 teacher_w: Sequence[float], *, dft_weight: float = 3.0, student: Sequence[Prediction] | None = None,
                 harvest: int = 0) -> tuple[list[Atoms], np.ndarray]:
    """(frames, weights): DFT frames at ``dft_weight``, pool frames labelled by the teacher at ``teacher_w``, and
    the ``harvest`` pool frames of largest student-against-teacher force error once more."""
    frames = [a.copy() for a in dft]
    for a in frames:
        a.info["is_dft"] = True
    weights = [float(dft_weight)] * len(frames)
    labelled = []
    for a, p, w in zip(pool, teacher, teacher_w):
        b = with_labels(a, p, weight=None)
        b.info["is_dft"] = False
        labelled.append(b)
        frames.append(b)
        weights.append(float(w))
    if harvest and student is not None and len(pool):
        err = np.array([float(np.sqrt(np.mean(atom_errors(s, t) ** 2))) for s, t in zip(student, teacher)])
        for i in np.argsort(err)[::-1][:harvest]:
            frames.append(labelled[int(i)])
            weights.append(float(teacher_w[int(i)]))
    return frames, np.asarray(weights, dtype=float)


class DistillStudentTrainer:
    """``fit`` runs ``auto_distill`` and returns the student bundle as a ``teacher.BundleModel``. ``report`` keeps
    the last run's report (gate, MD parity, speed) for the controller's validation check."""

    presets = ("fast50", "balanced", "accurate")

    def __init__(self, workdir: str | Path, *, budget: str = "standard", dispersion: str | None = None,
                 teacher_bundle: str | Path | None = None, device: int = 0, seed: int = 42, distill_fn=None,
                 model_factory=None, **distill_kw):
        self.workdir = Path(workdir)
        self.budget, self.dispersion = budget, dispersion
        self.teacher_bundle = teacher_bundle
        self.device, self.seed = device, seed
        self.distill_fn = distill_fn
        self.model_factory = model_factory
        self.distill_kw = distill_kw
        self.fits = 0
        self.report: dict = {}

    def fit(self, frames: Sequence[Atoms], weights: Sequence[float], preset: str = "fast50"):
        from ase.io import write
        fn = self.distill_fn
        if fn is None:
            from ..distill.auto import auto_distill as fn
        factory = self.model_factory
        if factory is None:
            from .teacher import BundleModel as factory
        out = self.workdir / f"student_{self.fits:04d}_{preset}"
        self.fits += 1
        out.mkdir(parents=True, exist_ok=True)
        dft, md = [], []
        for a, w in zip(frames, weights):
            b = a.copy()
            if b.info.get("is_dft"):
                dft.append(b)
            else:
                b.info[WEIGHT_KEY] = float(w)
                md.append(b)
        if md:
            write(out / "teacher_frames.extxyz", md, format="extxyz")
        if dft:
            write(out / "dft_frames.extxyz", dft, format="extxyz")
        dft_w = float(max((w for a, w in zip(frames, weights) if a.info.get("is_dft")), default=3.0))
        res = fn(md_data=str(out / "teacher_frames.extxyz") if md else None,
                 dft_data=str(out / "dft_frames.extxyz") if dft else None,
                 teacher=str(self.teacher_bundle) if self.teacher_bundle else None, trusted=True,
                 output=str(out), speed=preset, budget=self.budget, dft_weight=dft_w, dispersion=self.dispersion,
                 md_weight_key=WEIGHT_KEY, no_teacher_aug=True, device=self.device, seed=self.seed,
                 verbose=False, **self.distill_kw)
        self.report = {"preset": preset, "bundle": str(res.bundle_path), "gate_passed": bool(res.gate_passed),
                       "md_parity_passed": bool(res.md_parity_passed), "speed_us_per_atom": res.speed_us_per_atom,
                       "test_f_mev": res.test_f_mev, "dft_frames": len(dft), "teacher_frames": len(md)}
        (out / "active_fit.json").write_text(json.dumps(self.report, indent=1))
        model = factory(res.bundle_path, device=self.device)
        model.validation_ok = bool(res.gate_passed and res.md_parity_passed)
        return model
