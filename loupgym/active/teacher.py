"""Teacher updates (plan 5.6): from the foundation checkpoint on all labelled frames D, with a committee.

- ``assign_folds``: K folds blocked by trajectory and condition, so a held-out frame is really unseen; a block
  keeps its fold from round to round.
- ``update_committee``: K members, each fine-tuned on D less one fold, and one member on all of D (the teacher).
  Every member starts from the foundation checkpoint, never from the last fine-tune.
- ``Committee``: the teacher's predictions, the members' force spread per atom, and the out-of-fold errors the
  error model is fitted on.
- ``FinetuneTeacherTrainer``: the real back end, ``loupgym.finetune`` (pure CUDA) on DFT frames with the
  strategy by data size, then the exported bundle as the model (``BundleModel``).

A trainer (twin or real) has ``zero_shot()`` and ``fit(frames, weights=None)``; a model has
``predict(frames) -> [Prediction]``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms

from .frames import SQRT3, Prediction, atom_errors, frame_id, reference


def block_of(a: Atoms) -> str:
    return f"{a.info.get('trajectory_id', frame_id(a))}|{a.info.get('condition', '')}"


def assign_folds(frames: Sequence[Atoms], k: int, rng: np.random.Generator, folds: dict | None = None) -> dict:
    """Map block -> fold for every block of ``frames``; blocks already in ``folds`` keep theirs, new blocks go
    to the folds with the fewest frames (ties broken at random)."""
    folds = dict(folds or {})
    count = np.zeros(k)
    sizes: dict[str, int] = {}
    for a in frames:
        sizes[block_of(a)] = sizes.get(block_of(a), 0) + 1
    for b, f in folds.items():
        count[f] += sizes.get(b, 0)
    new = [b for b in sizes if b not in folds]
    for b in rng.permutation(np.array(new, dtype=object)) if new else []:
        low = np.flatnonzero(count == count.min())
        f = int(rng.choice(low))
        folds[str(b)] = f
        count[f] += sizes[str(b)]
    return folds


@dataclass
class Committee:
    teacher: object                       # the member on all of D
    members: list = field(default_factory=list)
    folds: dict = field(default_factory=dict)

    def predict(self, frames: Sequence[Atoms]) -> list[Prediction]:
        return self.teacher.predict(frames)

    def member_predictions(self, frames: Sequence[Atoms]) -> list[list[Prediction]]:
        return [m.predict(frames) for m in self.members]

    @staticmethod
    def spread(member_preds: list[list[Prediction]]) -> list[np.ndarray]:
        """Per-atom force spread: RMS over members of the deviation from their mean, per component."""
        if not member_preds:
            return []
        out = []
        for f in range(len(member_preds[0])):
            F = np.stack([np.asarray(m[f].forces) for m in member_preds])
            dev = F - F.mean(axis=0, keepdims=True)
            out.append(np.sqrt(np.mean(np.sum(dev ** 2, axis=2), axis=0)) / SQRT3)
        return out

    def oof_errors(self, frames: Sequence[Atoms]) -> list[np.ndarray]:
        """Per-atom error against the labels of the member whose fold held each frame out."""
        out = []
        for a in frames:
            m = self.members[self.folds[block_of(a)]]
            out.append(atom_errors(m.predict([a])[0], reference(a)))
        return out


def update_committee(trainer, frames: Sequence[Atoms], weights: Sequence[float] | None, folds: dict, k: int
                     ) -> Committee:
    """K fold members and one member on all of ``frames`` (each from the foundation, ``trainer.fit``)."""
    w = np.ones(len(frames)) if weights is None else np.asarray(weights, dtype=float)
    members = []
    for fold in range(k):
        keep = [i for i, a in enumerate(frames) if folds[block_of(a)] != fold]
        members.append(trainer.fit([frames[i] for i in keep], w[keep]))
    return Committee(trainer.fit(frames, w), members, dict(folds))


# ---------------------------------------------------------------- the real back end (GPU, loupgym.finetune)
def teacher_strategy(n_frames: int, model: str) -> str:
    """Fine-tune strategy by data size (plan 5.6): ``readout`` under 20 frames, ``top`` for MH-1 with little
    data (under 200 frames), ``full`` beyond."""
    if n_frames < 20:
        return "readout"
    if "mh1" in model.lower().replace("-", "") and n_frames < 200:
        return "top"
    return "full"


def reset_system(ff) -> None:
    """Make ``ff.engine_for`` set the system again on its next call (the neighbour list and plans go).

    An ILMLIP engine (the students' family) keeps the first cell it was given: called on a frame of another cell
    with the same atoms, ``evaluate`` returned forces 200-1,050 meV/A RMS off a fresh engine's (M0, 30 November
    2026; the generic family is not affected). Setting the system again gives the fresh engine's forces, so
    every engine use here does that whenever the cell changes."""
    if hasattr(ff, "_system"):
        ff._system = None


def _cell_key(a: Atoms):
    return tuple(bool(p) for p in a.pbc), np.asarray(a.cell.array, dtype=np.float64).tobytes()


class BundleModel:
    """A ``.loup`` bundle as a model: ``predict`` through the engine (``loupgym.data.label_frames_with_teacher``),
    with the system set again whenever the cell changes (``reset_system``)."""

    def __init__(self, bundle: str | Path, *, head: str | None = None, device: int = 0, forcefield=None):
        self.bundle = Path(bundle)
        self.head = head
        self.device = device
        self._ff = forcefield

    def forcefield(self):
        if self._ff is None:
            import loupmd
            self._ff = loupmd.load(str(self.bundle), self.head, trusted=True, device=self.device)
        return self._ff

    def predict(self, frames):
        from ..data import label_frames_with_teacher
        ff = self.forcefield()
        out, last = [], None
        for raw in frames:
            key = _cell_key(raw)
            if key != last or not all(raw.pbc):        # a padded non-periodic frame gets a box of its own
                reset_system(ff)
            last = key
            a = label_frames_with_teacher([raw], ff, per_atom=False)[0]
            s = a.info.get("REF_stress")
            out.append(Prediction(float(a.info["REF_energy"]), np.asarray(a.arrays["REF_forces"]),
                                  None if s is None else np.asarray(s).reshape(3, 3)))
        return out


class FinetuneTeacherTrainer:
    """``fit`` fine-tunes the foundation ``model`` (head ``head``) on the frames with ``loupgym.finetune`` and
    returns the exported bundle as a ``BundleModel``. Each fit gets its own folder under ``workdir``."""

    def __init__(self, model: str, workdir: str | Path, *, head: str | None = None, epochs: int = 30,
                 anchor_weight: float = 1e-2, replay_data=None, device: int = 0, seed: int = 42,
                 finetune_fn=None, model_factory=BundleModel, zero_shot_bundle: str | Path | None = None,
                 **finetune_kw):
        self.model, self.head = model, head
        self.workdir = Path(workdir)
        self.epochs, self.anchor_weight = epochs, anchor_weight
        self.replay_data, self.device, self.seed = replay_data, device, seed
        self.finetune_fn = finetune_fn
        self.model_factory = model_factory
        self.zero_shot_bundle = zero_shot_bundle
        self.finetune_kw = finetune_kw
        self.fits = 0
        self.log: list[dict] = []

    def zero_shot(self):
        if self.zero_shot_bundle is None:
            raise ValueError("give zero_shot_bundle: the foundation model exported for the system's species")
        return self.model_factory(self.zero_shot_bundle, head=self.head, device=self.device)

    def fit(self, frames: Sequence[Atoms], weights: Sequence[float] | None = None):
        from ase.io import write
        fn = self.finetune_fn
        if fn is None:
            from ..finetune import finetune as fn
        out = self.workdir / f"fit_{self.fits:04d}"
        self.fits += 1
        out.mkdir(parents=True, exist_ok=True)
        train = []
        for i, a in enumerate(frames):
            b = a.copy()
            b.info["distill_weight"] = float(1.0 if weights is None else weights[i])
            train.append(b)
        write(out / "train.extxyz", train, format="extxyz")
        strategy = teacher_strategy(len(train), self.model)
        res = fn(model=self.model, head=self.head, train_data=str(out / "train.extxyz"), output=str(out),
                 strategy=strategy, epochs=self.epochs, anchor_weight=self.anchor_weight,
                 replay_data=self.replay_data, device=self.device, seed=self.seed, verbose=False,
                 **self.finetune_kw)
        row = {"fit": out.name, "frames": len(train), "strategy": strategy,
               "wall_time_s": getattr(res, "wall_time_s", None), "gate_passed": getattr(res, "gate_passed", None),
               "bundle": str(getattr(res, "bundle_path", ""))}
        self.log.append(row)
        (out / "active_fit.json").write_text(json.dumps(row, indent=1))
        if getattr(res, "bundle_path", None) is None:
            raise RuntimeError(f"the fine-tune in {out} exported no bundle")
        return self.model_factory(res.bundle_path, head=None, device=self.device)
