"""The label store: append-only, keyed by frame hash and protocol hash, with provenance (plan step 3).

A record is one line of ``records.jsonl`` in the store's folder. A line is written, flushed and synced before
``add`` returns, so a crash loses at most the line being written; a torn last line is skipped on reading. Floats
go through JSON's shortest repr, so arrays come back bit for bit.

Every record carries:

- the geometry (species, positions, cell, periodicity) and the labels: free energy, forces, stress (eV, A; ASE's
  sign), with the D3 part apart when the protocol has one;
- ``status``: ``ok``, ``failed`` (no label after two tries) or ``rejected`` (a label that failed acceptance);
- ``details``: convergence (``converged``, SCF steps, ``rho_err``, ``eig_residual``, ``top_occupation``, gap,
  magnetisation), wall time, tries, error text;
- ``provenance``: protocol hash, code versions, pseudopotential hashes, round, stratum, trajectory, selection
  share and score.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from ase import Atoms

from .frames import Prediction
from .frames import frame_id as _frame_id

STATUSES = ("ok", "failed", "rejected")


def _plain(x):
    """``x`` with numpy scalars and arrays turned into Python numbers and lists, inside dicts, lists and tuples:
    tags read back from extxyz are numpy scalars (``time`` comes back as ``int64``), which JSON refuses."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


@dataclass
class LabelRecord:
    frame_id: str
    protocol_hash: str
    status: str
    numbers: list
    positions: list
    cell: list
    pbc: list
    energy: float | None = None
    forces: list | None = None
    stress: list | None = None           # 3x3
    energy_d3: float | None = None
    forces_d3: list | None = None
    stress_d3: list | None = None
    details: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"record status {self.status!r}: expected one of {STATUSES}")

    @classmethod
    def from_atoms(cls, atoms: Atoms, protocol_hash: str, status: str, *, energy=None, forces=None, stress=None,
                   energy_d3=None, forces_d3=None, stress_d3=None, details=None, provenance=None) -> "LabelRecord":
        def lst(x):
            return None if x is None else np.asarray(x, dtype=np.float64).tolist()

        prov = {k: atoms.info[k] for k in ("trajectory_id", "stratum", "condition", "time") if k in atoms.info}
        prov.update(provenance or {})
        return cls(
            frame_id=_frame_id(atoms), protocol_hash=protocol_hash, status=status,
            numbers=[int(z) for z in atoms.numbers], positions=lst(atoms.positions), cell=lst(atoms.cell.array),
            pbc=[bool(p) for p in atoms.pbc], energy=None if energy is None else float(energy), forces=lst(forces),
            stress=None if stress is None else lst(np.asarray(stress).reshape(3, 3)),
            energy_d3=None if energy_d3 is None else float(energy_d3), forces_d3=lst(forces_d3),
            stress_d3=None if stress_d3 is None else lst(np.asarray(stress_d3).reshape(3, 3)),
            details=_plain(dict(details or {})), provenance=_plain(prov),
        )

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_atoms(self, *, without_d3: bool = False) -> Atoms:
        """The frame with its labels as ``REF_*`` and its tags; ``without_d3`` subtracts the stored D3 part."""
        a = Atoms(numbers=self.numbers, positions=self.positions, cell=self.cell, pbc=self.pbc)
        for k in ("trajectory_id", "stratum", "condition", "time"):
            if k in self.provenance:
                a.info[k] = self.provenance[k]
        a.info["frame_id"] = self.frame_id
        a.info["protocol_hash"] = self.protocol_hash
        if self.ok:
            p = self.prediction(without_d3=without_d3)
            a.info["REF_energy"] = p.energy
            a.arrays["REF_forces"] = p.forces
            if p.stress is not None and all(self.pbc):
                a.info["REF_stress"] = p.stress
        return a

    def prediction(self, *, without_d3: bool = False) -> Prediction:
        if not self.ok:
            raise ValueError(f"record {self.frame_id[:12]} has no label ({self.status})")
        e = float(self.energy)
        f = np.asarray(self.forces, dtype=np.float64)
        s = None if self.stress is None else np.asarray(self.stress, dtype=np.float64)
        if without_d3 and self.energy_d3 is not None:
            e -= float(self.energy_d3)
            if self.forces_d3 is not None:
                f = f - np.asarray(self.forces_d3, dtype=np.float64)
            if s is not None and self.stress_d3 is not None:
                s = s - np.asarray(self.stress_d3, dtype=np.float64)
        return Prediction(e, f, s)

    def to_json(self) -> str:
        return json.dumps(_plain(asdict(self)), separators=(",", ":"), allow_nan=True)

    @classmethod
    def from_json(cls, line: str) -> "LabelRecord":
        return cls(**json.loads(line))


class LabelStore:
    """``LabelStore(folder)``: the records of ``folder/records.jsonl``. One record per frame and protocol; a
    second ``add`` of the same pair is refused (returns False), so a label is never silently replaced."""

    FILE = "records.jsonl"

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / self.FILE
        self._records: dict[tuple[str, str], LabelRecord] = {}
        self._order: list[tuple[str, str]] = []
        self.torn_lines = 0
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = LabelRecord.from_json(line)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        self.torn_lines += 1
                        continue
                    key = (rec.frame_id, rec.protocol_hash)
                    if key not in self._records:
                        self._records[key] = rec
                        self._order.append(key)

    def __len__(self) -> int:
        return len(self._order)

    def __contains__(self, key) -> bool:
        return tuple(key) in self._records

    def add(self, record: LabelRecord) -> bool:
        key = (record.frame_id, record.protocol_hash)
        if key in self._records:
            return False
        line = record.to_json()
        with open(self.path, "a+b") as f:
            # a writer that died mid-line left no newline: start a fresh line, so the new record stays whole
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    line = "\n" + line
            f.write((line + "\n").encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        self._records[key] = record
        self._order.append(key)
        return True

    def extend(self, records: Iterable[LabelRecord]) -> int:
        return sum(self.add(r) for r in records)

    def get(self, frame_id: str, protocol_hash: str) -> LabelRecord | None:
        return self._records.get((frame_id, protocol_hash))

    def records(self, protocol_hash: str | None = None, status: str | None = "ok") -> Iterator[LabelRecord]:
        for key in self._order:
            r = self._records[key]
            if protocol_hash is not None and r.protocol_hash != protocol_hash:
                continue
            if status is not None and r.status != status:
                continue
            yield r

    def frames(self, protocol_hash: str, *, without_d3: bool = False) -> list[Atoms]:
        return [r.to_atoms(without_d3=without_d3) for r in self.records(protocol_hash)]

    def summary(self) -> dict:
        out: dict = {}
        for r in self.records(status=None):
            row = out.setdefault(r.protocol_hash, {s: 0 for s in STATUSES})
            row[r.status] += 1
        return out
