"""CPU fingerprints for prepare_prototype.py (geometry only, no fitted scales).

A chemistry-blind, density-normalized projection of periodic PDD, *not* full
PDD matching: Widdowson & Kurlin, https://arxiv.org/abs/2108.04798. Neighbour
ranks 1..12 are compared separately; retain 8 equal-mass bins of each site's
order statistics. Equal weights per site ensure supercell invariance. The
projection loses correlations, so rejecting near neighbours can over-exclude.
It is not a proof of structural novelty under arbitrary distortion.
"""

from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np
from scipy.spatial import cKDTree
import spglib


SYMPREC = (0.03, 0.15)  # Cartesian Angstrom
K = 12
BINS = 8


@lru_cache(maxsize=128)
def shifts(bounds):
    return np.indices(tuple(2 * b + 1 for b in bounds)).reshape(3, -1).T - bounds


@lru_cache(maxsize=128)
def weights(n):
    # Exact overlap between n equal site masses and BINS quantile intervals.
    edges = np.arange(BINS + 1)[:, None] * n
    sites = np.arange(n + 1) * BINS
    return np.diff(np.diff(np.minimum(edges, sites), axis=1), axis=0) / n


def periodic_profile(cell, frac):
    n = len(frac)
    scale = np.cbrt(abs(np.linalg.det(cell)) / n)
    radius = 1.65 * scale
    density = np.linalg.norm(np.linalg.inv(cell), axis=0)
    pos = (frac % 1) @ cell
    while True:
        # For |v| < R each fractional component is < R / perpendicular height.
        # Wrapped site differences are < 1. The bound also covers skew lattices.
        offsets = shifts(tuple(np.ceil(radius * density).astype(int))) @ cell
        points = (pos + offsets[:, None]).reshape(-1, 3)
        distances = cKDTree(points).query(pos, k=K + 1)[0][:, 1:]
        if distances.max() < radius:
            break
        radius = distances.max() * 1.001
    profile = (weights(n) @ np.sort(distances, axis=0)) / scale
    return profile.ravel(), float(distances[:, 0].min())


def orbit_key(sg, letters):
    # Erase element names AND the allocation of Wyckoff orbits to elements.
    return f'{sg}:' + ''.join(sorted(letters))


def parent_key(label):
    """Convert an OMat24 parent_prototype_label to the same orbit convention."""
    if not label:
        return None
    _, _, sg, *groups = label.split(':', 1)[0].split('_')
    letters = []
    for group in groups:
        if not re.fullmatch(r'(?:\d*[a-zA-Z])+', group):
            raise ValueError(f'Unrecognized Wyckoff group: {label}')
        for count, letter in re.findall(r'(\d*)([a-zA-Z])', group):
            letters.extend([letter] * int(count or 1))
    return orbit_key(int(sg), letters)


def composition(numbers):
    counts = sorted(Counter(numbers).values())
    divisor = math.gcd(*counts)
    return tuple(n // divisor for n in counts)


def fingerprint(frame):
    cell, positions, numbers = frame
    frac = positions @ np.linalg.inv(cell)
    profile, distance = periodic_profile(cell, frac)
    keys = []
    # Togo et al., spglib, https://doi.org/10.1080/27660400.2024.2384822.
    # Preserve equality of site types in the symmetry search, not in the key.
    for tol in SYMPREC:
        ds = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=tol)
        if ds is None:
            keys.append(None)
        else:
            reps = np.unique(ds.crystallographic_orbits)
            keys.append(orbit_key(ds.number, (ds.wyckoffs[i] for i in reps)))
    return keys, profile, distance
