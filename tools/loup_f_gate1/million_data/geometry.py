"""Exact periodic short-contact guard and canonical geometry fingerprints."""

from ctypes import CDLL, byref, c_char_p, c_double, c_int, c_void_p
from functools import lru_cache
from hashlib import sha256

import numpy as np
from boundary import Z

_dist = CDLL("./tmp/geometry.so").distances
_dist.argtypes = [c_int, c_char_p] + 7 * [c_void_p]
_dist.restype = c_double


@lru_cache(None)
def scratch(n):
    return np.empty(n * (n - 1) // 2, "<i8"), np.empty((n, 2), "<i8"), np.empty((n, 2), "<i8")


def geometry(z, cell, pos):
    n = len(z)
    assert n >= 2 and cell.shape == (3, 3) and pos.shape == (n, 3)
    assert np.isfinite(cell).all() and np.isfinite(pos).all()
    vol = abs(np.linalg.det(cell))
    inv = np.linalg.inv(cell)
    norm = np.linalg.norm(inv, axis=0)
    frac = (pos @ inv) % 1
    assert norm.max() < 20 and cell.flags.c_contiguous and cell.dtype == np.float64
    pairs, xyz, grid = scratch(n)
    heavy = c_double()
    d = _dist(
        n,
        z,
        frac.ctypes.data,
        cell.ctypes.data,
        norm.ctypes.data,
        pairs.ctypes.data,
        xyz.ctypes.data,
        grid.ctypes.data,
        byref(heavy),
    )
    # Volume and sorted species-labelled distances, at 1e-6 A^3 and A.
    mic = sha256(round(vol * 1e6).to_bytes(8, "little"))
    mic.update(pairs)
    base = sha256(np.rint(cell * 1e4).astype("<i8"))

    def fingerprint(rows):
        h = base.copy()
        h.update(rows[np.lexsort((rows[:, 1], rows[:, 0]))])
        return h.digest()

    return (
        (mic.digest(), fingerprint(xyz), fingerprint(grid)),
        d,
        heavy.value,
        vol / n,
        norm.max(),
        frac @ cell,
    )


def decode(frame):
    n, h, a = frame
    assert b'pbc="T T T"' in h

    def numbers(tag):
        return np.fromstring(h.split(tag + b'="')[1].split(b'"')[0], sep=" ")

    cell = numbers(b"Lattice").reshape(3, 3)
    s = numbers(b"stress")
    e = float(h.split(b" energy=")[1].split()[0])
    fields = [r.split() for r in a]
    z = bytes(Z[t[0].decode()] for t in fields)
    values = np.array([t[1:] for t in fields], float)
    assert (
        values.shape == (int(n), 6)
        and np.isfinite(values).all()
        and np.isfinite(e)
        and np.isfinite(s).all()
    )
    assert len(s) in (6, 9)
    return z, cell, values[:, :3], values[:, 3:], e, s
