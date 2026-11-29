"""Close-contact frames and per-pair ZBL radii: the short range of a distilled student.

A student trained on equilibrium MD alone sees no pair closer than the data's closest one, and nothing in its loss
keeps it from a deep well just below that distance. The benchmark water student had one (-59 eV for two rigid waters
at O-H 1.25 A, where the teacher gives +0.8 eV), and about one 2 ps Langevin block in ten blew up at 5,184 atoms.
The frames made here start from training frames and push a few sites per frame below the data's closest pairs, where
300 K MD can still go when the student is wrong there:

- ``inter:A-B``: an A...B contact between two molecules (two atoms in a system without molecules). The molecule that
  holds B is rotated rigidly about B (by up to 60 degrees) and moved along the contact line to the target distance.
- ``bond:A-B``: a compressed A-B bond inside a molecule; the bond's terminal atom moves along the bond.
- ``angle:A-B``: two atoms bonded to a common centre (the H-O-H of water) brought closer by closing the angle, with
  the bond lengths kept.

Every frame is labelled by the teacher and tagged ``regime=close``. A frame is rejected when the teacher puts it more
than ``e_hole`` (0.5 eV) below its base frame (a hole of the teacher's own, which the student must not learn) or has a
force above ``f_max`` (80 eV/A).

The default kinds and ranges come from the data (``default_contact_kinds``): each kind's upper end is 1.02 times the
closest such pair in the training frames, its lower end a fraction of that (0.45 for intermolecular pairs with
hydrogen, 0.76 for other intermolecular pairs, 0.82 for bonds, 0.78 for angles). For the water of the benchmarks
(MACE-OFF24-medium labels) this gives the ranges of the hand-made labels that fixed the student (``water_zG``).

``zbl_radii_from_data`` sets the ZBL radius of each pair to 0.85 times the closest such pair in the data (never below
the default 0.65 (r_cov,a + r_cov,b)), so the ZBL term stays off in normal MD and takes over below the data.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols, covalent_radii

from loupmd.errors import InputError

REGIME = "close"
BOND_SCALE = 1.25          # covalent bond: d < 1.25 (r_cov,a + r_cov,b), as analyze.detect_molecules
LO_FRACTION = {"inter_h": 0.45, "inter": 0.76, "bond": 0.82, "angle": 0.78}
HI_FACTOR = 1.02
KIND_WEIGHT = {"inter_h": 2.0, "inter": 1.0, "bond": 2.0, "angle": 3.0}
INTRA_SHARE = 0.25         # share of the sites that go to bonds and angles when the system has molecules
FLOOR_FRACTION = 0.92      # no other intermolecular pair may end closer than this times its kind's lower end
ZBL_DATA_FRACTION = 0.85
MAX_ROTATION = np.pi / 3.0


@dataclass(frozen=True)
class ContactKind:
    """One kind of close contact: ``mode`` is ``inter``, ``bond`` or ``angle``; distances in A."""

    name: str
    mode: str
    za: int
    zb: int
    lo: float
    hi: float
    weight: float


def _symbol(z: int) -> str:
    return chemical_symbols[int(z)]


def kind_name(mode: str, za: int, zb: int) -> str:
    a, b = sorted((int(za), int(zb)))
    return f"{mode}:{_symbol(a)}-{_symbol(b)}"


def parse_element(token: str) -> int:
    """An element given as a symbol (``O``) or an atomic number (``8``)."""
    t = str(token).strip()
    if t.isdigit():
        z = int(t)
        if 1 <= z < len(chemical_symbols):
            return z
    elif t in atomic_numbers:
        return int(atomic_numbers[t])
    raise InputError(f"unknown element {token!r}")


def _parse_pair(token: str) -> tuple[int, int]:
    parts = str(token).strip().split("-")
    if len(parts) != 2:
        raise InputError(f"expected an element pair like O-H, got {token!r}")
    return parse_element(parts[0]), parse_element(parts[1])


# ---------------------------------------------------------------------------------------------------------- geometry
def _mic(at: Atoms, v: np.ndarray) -> np.ndarray:
    """Minimum-image vectors along the periodic axes of ``at`` (orthorhombic exact; fine for mild skew)."""
    v = np.asarray(v, dtype=np.float64)
    pbc = np.asarray(at.pbc, dtype=bool)
    if not pbc.any() or abs(float(np.linalg.det(at.cell.array))) < 1e-8:
        return v
    c = at.cell.array
    f = np.linalg.solve(c.T, np.atleast_2d(v).T).T
    f[:, pbc] -= np.round(f[:, pbc])
    return (f @ c).reshape(v.shape)


def _neighbours(at: Atoms, cutoff: float):
    """``i, j, d`` of every ordered pair closer than ``cutoff``."""
    if all(at.pbc) and abs(float(np.linalg.det(at.cell.array))) > 1e-8:
        try:
            from matscipy.neighbours import neighbour_list

            return neighbour_list("ijd", at, float(cutoff))
        except ImportError:
            pass
    from ase.neighborlist import neighbor_list

    return neighbor_list("ijd", at, float(cutoff))


def molecule_ids(at: Atoms, mol_key: str = "mol_id") -> np.ndarray:
    """The frame's molecule IDs: ``mol_key`` if present, else covalent clusters, else one ID per atom."""
    if mol_key in at.arrays:
        return np.asarray(at.arrays[mol_key], dtype=np.int64)
    from .analyze import detect_molecules

    mid = detect_molecules(at)
    return np.asarray(mid, dtype=np.int64) if mid is not None else np.arange(len(at), dtype=np.int64)


def _bonds(at: Atoms, mid: np.ndarray) -> np.ndarray:
    """Covalent bonds inside molecules as rows ``(i, j)``, ``i < j``."""
    z = at.numbers
    rc = np.asarray([covalent_radii[int(x)] for x in z])
    cut = BOND_SCALE * 2.0 * float(rc.max()) if len(z) else 0.0
    if cut <= 0.0:
        return np.zeros((0, 2), dtype=np.int64)
    i, j, d = _neighbours(at, cut)
    keep = (i < j) & (mid[i] == mid[j]) & (d < BOND_SCALE * (rc[i] + rc[j]))
    return np.stack([i[keep], j[keep]], axis=1).astype(np.int64)


def _angles(bonds: np.ndarray, n_atoms: int) -> np.ndarray:
    """Rows ``(c, x, y)``, ``x < y``: two atoms bonded to the same centre."""
    nb: list[list[int]] = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        nb[int(i)].append(int(j))
        nb[int(j)].append(int(i))
    out = [(c, min(x, y), max(x, y)) for c in range(n_atoms) for k, x in enumerate(nb[c]) for y in nb[c][k + 1:]]
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def _species_key(za: int, zb: int) -> tuple[int, int]:
    return (int(za), int(zb)) if int(za) <= int(zb) else (int(zb), int(za))


def data_minima(frames: Sequence[Atoms], mol_key: str = "mol_id", cutoff: float = 6.0) -> dict:
    """Closest pairs in ``frames`` by kind: ``{(mode, za, zb): d_min}`` for ``mode`` in inter / bond / angle, plus
    ``("any", za, zb)`` over every pair (``za <= zb``)."""
    out: dict[tuple[str, int, int], float] = {}

    def note(mode, za, zb, d):
        key = (mode, *_species_key(za, zb))
        if d < out.get(key, np.inf):
            out[key] = float(d)

    def note_rows(mode, z, a, b, d):
        za, zb = np.minimum(z[a], z[b]), np.maximum(z[a], z[b])
        for pa, pb in np.unique(np.stack([za, zb], axis=1), axis=0):
            s = (za == pa) & (zb == pb)
            note(mode, int(pa), int(pb), d[s].min())

    for at in frames:
        z = np.asarray(at.numbers)
        mid = molecule_ids(at, mol_key)
        i, j, d = _neighbours(at, cutoff)
        k = i < j
        i, j, d = i[k], j[k], d[k]
        if len(d):
            note_rows("any", z, i, j, d)
            inter = mid[i] != mid[j]
            if inter.any():
                note_rows("inter", z, i[inter], j[inter], d[inter])
        if len(mid) and np.any(np.bincount(mid - mid.min()) >= 2):
            bonds = _bonds(at, mid)
            if len(bonds):
                pos = at.positions
                db = np.linalg.norm(_mic(at, pos[bonds[:, 1]] - pos[bonds[:, 0]]), axis=-1)
                note_rows("bond", z, bonds[:, 0], bonds[:, 1], db)
                ang = _angles(bonds, len(at))
                if len(ang):
                    da = np.linalg.norm(_mic(at, pos[ang[:, 2]] - pos[ang[:, 1]]), axis=-1)
                    note_rows("angle", z, ang[:, 1], ang[:, 2], da)
    return out


def default_contact_kinds(frames: Sequence[Atoms], mol_key: str = "mol_id") -> list[ContactKind]:
    """Contact kinds and distance ranges from the data's closest pairs (see the module's docstring)."""
    mins = data_minima(frames, mol_key)
    inter, intra = [], []
    for (mode, za, zb), dmin in sorted(mins.items()):
        if mode == "any":
            continue
        cls = ("inter_h" if 1 in (za, zb) else "inter") if mode == "inter" else mode
        hi = HI_FACTOR * dmin
        kind = ContactKind(kind_name(mode, za, zb), mode, za, zb, round(LO_FRACTION[cls] * hi, 4), round(hi, 4),
                           KIND_WEIGHT[cls])
        (inter if mode == "inter" else intra).append(kind)
    out = []
    for group, share in ((inter, 1.0 - INTRA_SHARE if intra else 1.0), (intra, INTRA_SHARE if inter else 1.0)):
        tot = sum(k.weight for k in group)
        out.extend(replace(k, weight=round(share * k.weight / tot, 6)) for k in group)
    return out


def parse_contact_ranges(specs) -> dict[str, tuple[float, float]]:
    """``KIND=LO:HI`` strings (or a mapping ``{KIND: (lo, hi)}``) to ``{kind name: (lo, hi)}``; ``KIND`` is
    ``inter:A-B``, ``bond:A-B`` or ``angle:A-B`` with symbols or atomic numbers, ``A-B`` alone meaning ``inter``."""
    if not specs:
        return {}
    items = specs.items() if isinstance(specs, Mapping) else []
    if not isinstance(specs, Mapping):
        parsed = []
        for s in ([specs] if isinstance(specs, str) else specs):
            for part in str(s).split(","):
                if not part.strip():
                    continue
                if "=" not in part or ":" not in part.split("=", 1)[1]:
                    raise InputError(f"contact range {part!r}: expected KIND=LO:HI, e.g. inter:O-H=0.70:1.45")
                k, v = part.split("=", 1)
                lo, hi = v.split(":", 1)
                parsed.append((k, (lo, hi)))
        items = parsed
    out = {}
    for k, (lo, hi) in items:
        k = str(k).strip()
        mode, pair = k.split(":", 1) if ":" in k else ("inter", k)
        if mode not in ("inter", "bond", "angle"):
            raise InputError(f"contact kind {k!r}: the mode is inter, bond or angle")
        za, zb = _parse_pair(pair)
        try:
            lo_f, hi_f = float(lo), float(hi)
        except ValueError as exc:
            raise InputError(f"contact range {k}: {lo}:{hi} is not a pair of numbers") from exc
        if not (math.isfinite(lo_f) and math.isfinite(hi_f) and 0.0 < lo_f < hi_f):
            raise InputError(f"contact range {k}: need 0 < LO < HI, got {lo_f}:{hi_f}")
        out[kind_name(mode, za, zb)] = (lo_f, hi_f)
    return out


def apply_contact_ranges(kinds: Sequence[ContactKind], ranges: Mapping[str, tuple[float, float]]) -> list[ContactKind]:
    """``kinds`` with the ranges of ``parse_contact_ranges`` put in; a named kind the data has no pair of is refused."""
    by_name = {k.name: k for k in kinds}
    unknown = sorted(set(ranges) - set(by_name))
    if unknown:
        raise InputError(f"contact kinds {unknown} have no pair in the training data; kinds there: {sorted(by_name)}")
    return [replace(k, lo=ranges[k.name][0], hi=ranges[k.name][1]) if k.name in ranges else k for k in kinds]


def contact_floors(kinds: Sequence[ContactKind]) -> dict[tuple[int, int], float]:
    """Closest distance any other intermolecular pair may end at in a contact frame, per species pair."""
    return {_species_key(k.za, k.zb): FLOOR_FRACTION * k.lo for k in kinds if k.mode == "inter"}


def _floor(floors, za, zb) -> float:
    return floors.get(_species_key(za, zb), 0.5 * (covalent_radii[int(za)] + covalent_radii[int(zb)]))


# ---------------------------------------------------------------------------------------------------------- ZBL radii
def zbl_radii_from_data(frames: Sequence[Atoms], elements: Sequence[int], fraction: float = ZBL_DATA_FRACTION,
                        mol_key: str = "mol_id") -> dict[tuple[int, int], float]:
    """ZBL radius per pair: ``fraction`` times the closest such pair in ``frames``, never below the default
    ``0.65 (r_cov,a + r_cov,b)``. Pairs the frames never bring within 6 A keep the default (not listed)."""
    mins = data_minima(frames, mol_key)
    out = {}
    els = {int(z) for z in elements}
    for (mode, za, zb), dmin in sorted(mins.items()):
        if mode != "any" or za not in els or zb not in els:
            continue
        default = 0.65 * (covalent_radii[za] + covalent_radii[zb])
        out[(za, zb)] = round(max(fraction * dmin, default), 4)
    return out


def parse_zbl_radii(spec, elements: Sequence[int]):
    """``None`` / ``"covalent"`` (the default radii), ``"data"`` (``zbl_radii_from_data``), or explicit radii:
    ``"H-H=1.1,O-H=0.8"`` (symbols or atomic numbers) or a mapping ``{"O-H": 0.8}`` / ``{(8, 1): 0.8}``.
    Returns None, ``"data"`` or ``{(za, zb): r}`` with ``za <= zb``."""
    if spec is None:
        return None
    if isinstance(spec, str):
        s = spec.strip()
        if s.lower() in ("", "covalent", "default"):
            return None
        if s.lower() == "data":
            return "data"
        items = []
        for part in s.split(","):
            if not part.strip():
                continue
            if "=" not in part:
                raise InputError(f"ZBL radius {part!r}: expected PAIR=R, e.g. O-H=0.8")
            k, v = part.split("=", 1)
            items.append((k, v))
    elif isinstance(spec, Mapping):
        items = list(spec.items())
    else:
        raise InputError(f"ZBL radii: expected 'covalent', 'data', 'A-B=R,...' or a mapping, got {type(spec).__name__}")
    els = {int(z) for z in elements}
    out = {}
    for k, v in items:
        za, zb = (int(k[0]), int(k[1])) if isinstance(k, tuple) else _parse_pair(k)
        if za not in els or zb not in els:
            raise InputError(f"ZBL radius {_symbol(za)}-{_symbol(zb)}: the system's elements are "
                             f"{[_symbol(z) for z in sorted(els)]}")
        try:
            r = float(v)
        except ValueError as exc:
            raise InputError(f"ZBL radius {k}={v} is not a number") from exc
        if not (math.isfinite(r) and r > 0.0):
            raise InputError(f"ZBL radius {k} must be finite and positive, got {v}")
        out[_species_key(za, zb)] = r
    return out or None


# ---------------------------------------------------------------------------------------------------------- sites
def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _floors_ok(at: Atoms, moved: np.ndarray, pair, mid: np.ndarray, floors) -> bool:
    """Every intermolecular pair with an atom in ``moved`` at or above its floor (the site's own pair excepted)."""
    z = np.asarray(at.numbers)
    pos = at.positions
    species = np.unique(z)
    skip = {int(pair[0]), int(pair[1])}
    for m in np.asarray(moved).ravel():
        d = np.linalg.norm(_mic(at, pos - pos[m]), axis=1)
        fl = np.empty(len(z))
        for s in species:
            fl[z == s] = _floor(floors, z[m], s)
        for j in np.flatnonzero((mid != mid[m]) & (d < fl)):
            if {int(m), int(j)} != skip:
                return False
    return True


class _Frame:
    """A frame being edited, with its molecules, bonds and angles (membership does not change with the moves)."""

    def __init__(self, at: Atoms, mol_key: str):
        self.at = at
        self.mid = molecule_ids(at, mol_key)
        self.mols = {int(m): np.flatnonzero(self.mid == m) for m in np.unique(self.mid)}
        self.molecular = any(len(v) > 1 for v in self.mols.values())
        self.bonds = _bonds(at, self.mid) if self.molecular else np.zeros((0, 2), dtype=np.int64)
        self.angles = _angles(self.bonds, len(at)) if self.molecular else np.zeros((0, 3), dtype=np.int64)
        self.degree = np.bincount(self.bonds.ravel(), minlength=len(at)) if len(self.bonds) else np.zeros(len(at), int)
        self.locked: set[int] = set()   # molecules a site has placed: no later site moves or uses them

    def free(self, *atoms) -> bool:
        return all(int(self.mid[a]) not in self.locked for a in atoms)

    def lock(self, *atoms) -> None:
        self.locked.update(int(self.mid[a]) for a in atoms)


def _far_from_used(at, cen, used, site_sep) -> bool:
    return all(np.linalg.norm(_mic(at, cen - u)) >= site_sep for u in used)


def _site(fr: _Frame, kind: ContactKind, rng, used, floors, site_sep: float, tries: int = 60):
    """Apply one site of ``kind`` to the frame in place; returns ``(centre, info)`` or None."""
    at, z, mid = fr.at, fr.at.numbers, fr.mid
    d_t = float(rng.uniform(kind.lo, kind.hi))
    for _ in range(tries):
        save = at.positions.copy()
        if kind.mode == "inter":
            z1, z2 = (kind.za, kind.zb) if rng.random() < 0.5 else (kind.zb, kind.za)
            cand = np.flatnonzero(z == z1)
            if not len(cand):
                return None
            a = int(cand[int(rng.integers(len(cand)))])
            cen = at.positions[a].copy()
            if not fr.free(a) or not _far_from_used(at, cen, used, site_sep):
                continue
            d = np.linalg.norm(_mic(at, at.positions - at.positions[a]), axis=1)
            sel = np.flatnonzero((z == z2) & (mid != mid[a]) & (d > d_t) & (d < kind.hi + 1.5))
            sel = np.asarray([b for b in sel if fr.free(b)], dtype=np.int64)
            if not len(sel):
                continue
            b = int(sel[int(rng.integers(len(sel)))])
            ib = fr.mols[int(mid[b])]
            R = _rotation(rng.normal(size=3), float(rng.uniform(0.0, MAX_ROTATION)))
            rel = _mic(at, at.positions[ib] - at.positions[b])
            at.positions[ib] = at.positions[b] + rel @ R.T
            v = _mic(at, at.positions[b] - at.positions[a])
            at.positions[ib] += (d_t / np.linalg.norm(v) - 1.0) * v
            moved, pair = ib, (a, b)
        elif kind.mode == "bond":
            rows = [r for r in fr.bonds if _species_key(z[r[0]], z[r[1]]) == (kind.za, kind.zb)]
            if not rows:
                return None
            i, j = (int(x) for x in rows[int(rng.integers(len(rows)))])
            # the terminal atom moves: fewer bonds, then the lighter one
            key = lambda k: (fr.degree[k], at.get_masses()[k])  # noqa: E731
            m, f = (i, j) if key(i) < key(j) else (j, i)
            cen = at.positions[f].copy()
            if not fr.free(f) or not _far_from_used(at, cen, used, site_sep):
                continue
            v = _mic(at, at.positions[m] - at.positions[f])
            at.positions[m] = at.positions[f] + v * (d_t / np.linalg.norm(v))
            moved, pair = np.array([m]), (f, m)
        else:  # angle: close the angle at the centre, bond lengths kept
            rows = [r for r in fr.angles if _species_key(z[r[1]], z[r[2]]) == (kind.za, kind.zb)]
            if not rows:
                return None
            c, x, y = (int(q) for q in rows[int(rng.integers(len(rows)))])
            if rng.random() < 0.5:
                x, y = y, x
            cen = at.positions[c].copy()
            if not fr.free(c) or not _far_from_used(at, cen, used, site_sep):
                continue
            v1 = _mic(at, at.positions[x] - at.positions[c])
            v2 = _mic(at, at.positions[y] - at.positions[c])
            l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            n = np.cross(v1, v2)
            cos_t = (l1 * l1 + l2 * l2 - d_t * d_t) / (2.0 * l1 * l2)
            if np.linalg.norm(n) < 1e-6 or abs(cos_t) > 1.0:
                continue
            th = math.acos(float(np.clip(v1 @ v2 / (l1 * l2), -1.0, 1.0)))
            at.positions[y] = at.positions[c] + _rotation(n, math.acos(cos_t) - th) @ v2
            moved, pair = np.array([y]), (x, y)
        a_, b_ = pair
        dd = float(np.linalg.norm(_mic(at, at.positions[b_] - at.positions[a_])))
        if abs(dd - d_t) > 1e-6 or not _floors_ok(at, moved, pair, mid, floors):
            at.positions[:] = save
            continue
        fr.lock(a_, b_)
        return cen, {"kind": kind.name, "d": round(dd, 5), "atoms": [int(a_), int(b_)]}
    return None


def _clean_copy(base: Atoms, mid: np.ndarray) -> Atoms:
    at = Atoms(numbers=base.numbers.copy(), positions=base.positions.copy(), cell=base.cell.array.copy(),
               pbc=base.pbc.copy())
    at.arrays["mol_id"] = np.asarray(mid, dtype=np.int64).copy()
    return at


def make_contact_frames(
    bases: Sequence[Atoms],
    teacher_ff,
    n_frames: int,
    *,
    kinds: Sequence[ContactKind],
    sites_per_frame: int = 3,
    per_atom: bool = True,
    seed: int = 0,
    tag: str = "train",
    mol_key: str = "mol_id",
    site_sep: float = 7.0,
    e_hole: float = -0.5,
    f_max: float = 80.0,
    max_tries: int | None = None,
    log_fn=None,
) -> tuple[list[Atoms], dict]:
    """``n_frames`` teacher-labelled close-contact frames made from ``bases`` (see the module's docstring).

    Each frame takes a random base frame and up to ``sites_per_frame`` sites at least ``site_sep`` A apart. The
    teacher labels the frame and its base (energy only); a frame more than ``-e_hole`` eV below its base, or with a
    force above ``f_max`` eV/A, is rejected. Returns ``(frames, report)``; the frames carry ``REF_energy``,
    ``REF_forces``, ``REF_stress`` (periodic bases), ``REF_ei`` (with ``per_atom`` and a teacher that has them),
    ``mol_id``, ``regime="close"``, ``contact_dE`` (teacher, eV, against the base) and ``contact_sites`` (JSON).
    """
    from ..data import label_frames_with_teacher

    if n_frames <= 0:
        return [], {"frames": 0}
    if not bases:
        raise InputError("contact frames need at least one base frame")
    if not kinds:
        raise InputError("contact frames need at least one contact kind")
    if sites_per_frame < 1:
        raise InputError(f"sites per contact frame must be at least 1, got {sites_per_frame}")
    rng = np.random.default_rng(seed)
    floors = contact_floors(kinds)
    p = np.asarray([max(float(k.weight), 0.0) for k in kinds], dtype=np.float64)
    if p.sum() <= 0:
        raise InputError("contact kinds need a positive weight")
    p /= p.sum()
    max_tries = int(max_tries if max_tries is not None else 20 * n_frames + 20)
    base_e: dict[int, float] = {}
    out: list[Atoms] = []
    rej = {"teacher_hole": 0, "force": 0, "no_site": 0}
    t0 = time.perf_counter()
    tries = 0
    while len(out) < n_frames and tries < max_tries:
        tries += 1
        bi = int(rng.integers(len(bases)))
        base = bases[bi]
        fr = _Frame(_clean_copy(base, molecule_ids(base, mol_key)), "mol_id")
        used, sites = [], []
        for _ in range(int(sites_per_frame)):
            r = _site(fr, kinds[int(rng.choice(len(kinds), p=p))], rng, used, floors, site_sep)
            if r is not None:
                used.append(r[0])
                sites.append(r[1])
        if not sites:
            rej["no_site"] += 1
            continue
        lab = label_frames_with_teacher([fr.at], teacher_ff, per_atom=per_atom, weight=1.0)[0]
        if bi not in base_e:
            b_lab = label_frames_with_teacher([_clean_copy(base, fr.mid)], teacher_ff, per_atom=False, weight=1.0)[0]
            base_e[bi] = float(b_lab.info["REF_energy"])
        de = float(lab.info["REF_energy"]) - base_e[bi]
        if not np.isfinite(de) or de < e_hole:
            rej["teacher_hole"] += 1
            continue
        if not np.all(np.isfinite(lab.arrays["REF_forces"])) or float(np.abs(lab.arrays["REF_forces"]).max()) > f_max:
            rej["force"] += 1
            continue
        lab.info.update(regime=REGIME, contact_dE=de, contact_base=bi, contact_sites=json.dumps(sites),
                        frame_id=f"{tag}-close-{len(out):04d}")
        out.append(lab)
        if log_fn is not None and len(out) % 50 == 0:
            log_fn(f"  {tag} contacts: {len(out)}/{n_frames} frames ({time.perf_counter() - t0:.0f} s), rejected {rej}")
    if log_fn is not None and len(out) < n_frames:
        log_fn(f"  {tag} contacts: only {len(out)} of {n_frames} frames after {tries} tries (rejected {rej})")
    by_kind: dict[str, list[float]] = {}
    for f in out:
        for s in json.loads(f.info["contact_sites"]):
            by_kind.setdefault(s["kind"], []).append(float(s["d"]))
    des = [float(f.info["contact_dE"]) for f in out]
    report = {
        "frames": len(out),
        "requested": int(n_frames),
        "sites_per_frame": int(sites_per_frame),
        "rejected": rej,
        "kinds": [asdict(k) for k in kinds],
        "sites": {k: {"n": len(v), "min": round(min(v), 4), "max": round(max(v), 4)} for k, v in sorted(by_kind.items())},
        "dE_base_eV": ({"min": round(min(des), 4), "median": round(float(np.median(des)), 4), "max": round(max(des), 4)}
                       if des else None),
        "fmax_eV_A": round(max(float(np.abs(f.arrays["REF_forces"]).max()) for f in out), 4) if out else None,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return out, report
