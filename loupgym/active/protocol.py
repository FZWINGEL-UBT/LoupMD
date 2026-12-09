"""The DFT protocol of a campaign (plan 5.1) and the acceptance checks of a label.

"DFT" means one protocol per campaign: code, functional, pseudopotential files, cutoff, k-points, smearing, spin,
Hubbard U, dispersion and SCF tolerances. Its hash goes with every label; labels of two protocols never share a
training set. Pseudopotentials enter the hash by their SHA-256, not their paths, so the same files on another
machine give the same protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping

import numpy as np

CODES = ("loupdft", "qe", "analytic", "replay")
XC = ("lda", "pbe", "r2scan")
# Teacher heads that go with a protocol's functional (plan 5.1): MH-1's PBE and r2SCAN heads.
DEFAULT_HEADS = {"pbe": "omat_pbe", "r2scan": "matpes_r2scan"}


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Protocol:
    """One reference level. Energies are LoupDFT's free energy F = E - TS (eV) plus D3 when ``d3`` is set."""

    code: str = "loupdft"
    xc: str = "pbe"
    pseudopotentials: tuple[tuple[str, str], ...] = ()   # (element, path)
    pseudo_sha256: tuple[tuple[str, str], ...] = ()       # (element, SHA-256 of the file)
    ecut_ev: float | None = None
    kpts: tuple[int, int, int] | None = None              # Monkhorst-Pack divisions; or
    kspacing: float | None = None                         # the largest k spacing (1/A, 2 pi included)
    kshift: tuple[int, int, int] | None = None            # Monkhorst-Pack shift per axis: 1 = half a step
    smearing: tuple[str, float] | None = None             # (name, width in eV)
    spin: bool = False
    hubbard: tuple[tuple[str, str, float], ...] = ()      # (element, shell, U in eV)
    d3: bool = False                                      # D3(BJ) added, and stored apart in every record
    scf: tuple[tuple[str, float], ...] = ()               # further engine parameters (tolerances)
    stress: bool = True                                   # stress labels for periodic bulk cells
    name: str = ""                                        # free text, not hashed

    def __post_init__(self):
        if self.code not in CODES:
            raise ValueError(f"protocol code {self.code!r}: expected one of {CODES}")
        if self.xc.lower() not in XC:
            raise ValueError(f"functional {self.xc!r}: expected one of {XC}")
        if self.kpts is not None and self.kspacing is not None:
            raise ValueError("give kpts or kspacing, not both")
        if self.kshift is not None and (len(self.kshift) != 3 or any(int(s) not in (0, 1) for s in self.kshift)):
            raise ValueError(f"kshift {self.kshift!r}: three values, each 0 or 1 (half a step)")

    # ---- serialisation and hash
    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("pseudopotentials", "pseudo_sha256", "hubbard", "scf"):
            d[k] = [list(x) for x in d[k]]
        for k in ("kpts", "kshift"):
            if d[k] is not None:
                d[k] = list(d[k])
        if d["smearing"] is not None:
            d["smearing"] = list(d["smearing"])
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "Protocol":
        d = dict(d)
        for k in ("pseudopotentials", "pseudo_sha256", "hubbard", "scf"):
            d[k] = tuple(tuple(x) for x in d.get(k, ()))
        for k in ("kpts", "kshift"):
            if d.get(k) is not None:
                d[k] = tuple(int(x) for x in d[k])
        if d.get("smearing") is not None:
            d["smearing"] = (str(d["smearing"][0]), float(d["smearing"][1]))
        return cls(**d)

    def hashed_fields(self) -> dict:
        d = self.to_dict()
        d.pop("name")
        d.pop("pseudopotentials")          # paths differ between machines; the files' hashes do not
        d["xc"] = d["xc"].lower()
        if not any(d["kshift"] or ()):
            d.pop("kshift")                # no shift: the hash of protocols written before the field existed
        return d

    def hash(self) -> str:
        if self.pseudopotentials and not self.pseudo_sha256 and self.code in ("loupdft", "qe"):
            raise ValueError("hash the pseudopotential files first (Protocol.with_pseudo_hashes)")
        blob = json.dumps(self.hashed_fields(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def with_pseudo_hashes(self) -> "Protocol":
        """The protocol with ``pseudo_sha256`` read from the files of ``pseudopotentials``."""
        return replace(self, pseudo_sha256=tuple((el, file_sha256(p)) for el, p in self.pseudopotentials))

    def pseudo_map(self) -> dict[str, str]:
        return dict(self.pseudopotentials)

    def kpoints_for(self, cell: np.ndarray) -> tuple[int, int, int]:
        """Monkhorst-Pack divisions: ``kpts`` as given, or the fewest that keep the spacing at most ``kspacing``."""
        if self.kpts is not None:
            return tuple(int(k) for k in self.kpts)
        if self.kspacing is None:
            return (1, 1, 1)
        rec = 2.0 * math.pi * np.linalg.inv(np.asarray(cell, dtype=np.float64)).T
        return tuple(max(1, int(math.ceil(float(np.linalg.norm(b)) / self.kspacing - 1e-9))) for b in rec)

    def teacher_head(self) -> str | None:
        return DEFAULT_HEADS.get(self.xc.lower())


@dataclass(frozen=True)
class Acceptance:
    """Checks a label must pass (plan 5.1). Non-convergence and failed checks usually mark an unphysical frame."""

    require_converged: bool = True
    max_top_occupation: float = 1e-3          # the engine's guard on the highest band's occupation
    max_net_force_ev_a: float = 1e-3          # after LoupDFT removes the mean force
    force_ceiling_ev_a: float = 50.0
    energy_window_ev_atom: float = 1.0        # around the median energy per atom of the frame's stratum
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping) -> "Acceptance":
        return cls(**dict(d))


def check_label(energy: float, forces: np.ndarray, natoms: int, details: Mapping, acc: Acceptance,
                stratum_median_ev_atom: float | None = None) -> list[str]:
    """The reasons a label fails ``acc`` (empty: accepted)."""
    why = []
    if not (math.isfinite(float(energy)) and np.all(np.isfinite(forces))):
        return ["non-finite energy or forces"]
    if acc.require_converged and not bool(details.get("converged", True)):
        why.append("SCF not converged")
    occ = details.get("top_occupation")
    if occ is not None and float(occ) > acc.max_top_occupation:
        why.append(f"top band occupied {float(occ):.2e} > {acc.max_top_occupation:.0e}")
    f = np.asarray(forces, dtype=np.float64).reshape(-1, 3)
    net = float(np.linalg.norm(f.sum(axis=0))) / max(1, len(f))
    if net > acc.max_net_force_ev_a:
        why.append(f"net force {net:.2e} eV/A per atom")
    fmax = float(np.linalg.norm(f, axis=1).max()) if len(f) else 0.0
    if fmax > acc.force_ceiling_ev_a:
        why.append(f"force {fmax:.1f} eV/A above the ceiling {acc.force_ceiling_ev_a:g}")
    if stratum_median_ev_atom is not None:
        de = abs(float(energy) / natoms - float(stratum_median_ev_atom))
        if de > acc.energy_window_ev_atom:
            why.append(f"energy {de:.2f} eV/atom from its stratum's median")
    return why
