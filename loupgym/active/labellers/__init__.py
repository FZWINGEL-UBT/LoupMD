"""``Labeller.label(frames) -> records`` (plan 5.1) and its back ends.

- ``ReplayLabeller``: reveals stored labels (benchmarks, tests); a frame without one fails.
- ``FunctionLabeller``: labels in this process with a callable (the synthetic twin's analytic "DFT").
- ``LoupDFTLabeller`` (``labellers.loupdft``): LoupDFT in its own environment, as a worker process that exchanges
  files with the loop, one frame per try through the ASE calculator, trajectories in time order.

Every back end tries a frame at most twice; a frame that fails twice gets a ``failed`` record, which is counted and
reported, never trained on. A label that fails the acceptance checks (``protocol.check_label``) gets a
``rejected`` record.
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable, Mapping, Sequence

import numpy as np
from ase import Atoms

from ..frames import Prediction, frame_hash, stratum
from ..protocol import Acceptance, Protocol, check_label
from ..store import LabelRecord


class Labeller:
    """Base class. ``label(frames, provenance=...)`` returns one record per frame, in the frames' order."""

    def __init__(self, protocol: Protocol, acceptance: Acceptance | None = None):
        self.protocol = protocol
        self.protocol_hash = protocol.hash()
        self.acceptance = acceptance or Acceptance()
        self.counts = {"frames": 0, "ok": 0, "failed": 0, "rejected": 0, "seconds": 0.0}
        self.stratum_medians: dict[str, float] = {}   # eV/atom; known medians from earlier rounds

    def label(self, frames: Sequence[Atoms], *, provenance: Mapping | Sequence[Mapping] | None = None
              ) -> list[LabelRecord]:
        raise NotImplementedError

    # ---- shared: acceptance and counting
    def _finish(self, frames: Sequence[Atoms], raw: list[dict], provenance) -> list[LabelRecord]:
        """``raw[i]``: ``{"energy", "forces", "stress", "energy_d3", ..., "details", "ok"}`` for ``frames[i]``."""
        if provenance is None or isinstance(provenance, Mapping):
            provs = [dict(provenance or {}) for _ in frames]
        else:
            provs = [dict(p) for p in provenance]
        medians = dict(self.stratum_medians)
        per = defaultdict(list)
        for a, r in zip(frames, raw):
            if r.get("ok"):
                per[stratum(a)].append(float(r["energy"]) / len(a))
        for s, v in per.items():
            if s not in medians and len(v) >= 3:
                medians[s] = float(np.median(v))
        out = []
        for a, r, prov in zip(frames, raw, provs):
            prov = {"protocol_hash": self.protocol_hash, "code": self.protocol.code, **prov,
                    **r.get("provenance", {})}
            if self.protocol.pseudo_sha256:
                prov.setdefault("pseudo_sha256", dict(self.protocol.pseudo_sha256))
            details = dict(r.get("details", {}))
            if not r.get("ok"):
                rec = LabelRecord.from_atoms(a, self.protocol_hash, "failed", details=details, provenance=prov)
            else:
                why = check_label(r["energy"], np.asarray(r["forces"]), len(a), details, self.acceptance,
                                  medians.get(stratum(a)))
                if why:
                    details["rejected"] = why
                kw = {k: r.get(k) for k in ("energy", "forces", "stress", "energy_d3", "forces_d3", "stress_d3")}
                rec = LabelRecord.from_atoms(a, self.protocol_hash, "rejected" if why else "ok",
                                             details=details, provenance=prov, **kw)
            self.counts[rec.status] += 1
            self.counts["frames"] += 1
            out.append(rec)
        return out


class FunctionLabeller(Labeller):
    """Labels in this process: ``fn(atoms, attempt) -> Prediction`` (or ``(Prediction, details)``). An exception
    fails the try; a second failure gives a ``failed`` record."""

    def __init__(self, protocol: Protocol, fn: Callable, acceptance: Acceptance | None = None):
        super().__init__(protocol, acceptance)
        self.fn = fn

    def label(self, frames, *, provenance=None):
        raw = []
        for a in frames:
            errors = []
            r = {"ok": False}
            t0 = time.perf_counter()
            for attempt in range(2):
                try:
                    out = self.fn(a, attempt)
                except Exception as err:          # a failed try: retried once, then set aside
                    errors.append(f"{type(err).__name__}: {err}")
                    continue
                pred, details = out if isinstance(out, tuple) else (out, {})
                r = {"ok": True, "energy": pred.energy, "forces": pred.forces, "stress": pred.stress,
                     "details": {"converged": True, **details}}
                break
            r.setdefault("details", {})
            r["details"].update(tries=attempt + 1, errors=errors, wall_s=round(time.perf_counter() - t0, 6))
            self.counts["seconds"] += time.perf_counter() - t0
            raw.append(r)
        return self._finish(frames, raw, provenance)


class ReplayLabeller(Labeller):
    """Reveals stored labels: ``source`` maps frame hashes to ``Prediction`` (or ``LabelRecord``). ``revealed``
    lists what was asked for, so a benchmark can count its labels."""

    def __init__(self, protocol: Protocol, source: Mapping, acceptance: Acceptance | None = None):
        super().__init__(protocol, acceptance)
        self.source = source
        self.revealed: list[str] = []

    @classmethod
    def from_frames(cls, protocol: Protocol, frames: Sequence[Atoms], **kw) -> "ReplayLabeller":
        from ..frames import reference
        return cls(protocol, {frame_hash(a): reference(a) for a in frames}, **kw)

    def label(self, frames, *, provenance=None):
        raw = []
        for a in frames:
            fid = frame_hash(a)
            self.revealed.append(fid)
            hit = self.source.get(fid)
            if hit is None:
                raw.append({"ok": False, "details": {"errors": ["not in the replay set"], "tries": 1}})
                continue
            if isinstance(hit, LabelRecord):
                if not hit.ok:
                    raw.append({"ok": False, "details": dict(hit.details)})
                    continue
                p = hit.prediction()
                raw.append({"ok": True, "energy": p.energy, "forces": p.forces, "stress": p.stress,
                            "energy_d3": hit.energy_d3, "forces_d3": hit.forces_d3, "stress_d3": hit.stress_d3,
                            "details": dict(hit.details)})
            else:
                p: Prediction = hit
                raw.append({"ok": True, "energy": p.energy, "forces": p.forces, "stress": p.stress,
                            "details": {"converged": True, "replay": True}})
        return self._finish(frames, raw, provenance)
