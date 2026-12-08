"""Reproduce the geometry-only support counts in design.md from the local study data.

Run with Python and NumPy from any directory. No force labels or molecule IDs are read.
Edges count once per physical pair. A "role" is one endpoint or one arm occurrence
on an axis. A single physical atom can contribute more than one role.
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / ".tmp_o"
SOURCES = {
    "oxide-valid": ("ws_hub/data/sto/valid.xyz", None),
    "oxide-5000K-train": ("md_ramp/data/sto/train_melt.xyz", "5000.0"),
    "water-valid": ("ws_hub/water_data/valid.xyz", None),
    "water-close": ("ws_hub/water_data/close_test.xyz", None),
}


def frames(path, temperature):
    with path.open(encoding="utf-8") as source:
        for line in source:
            count = int(line)
            header = next(source)
            keep = temperature is None or f"temperature_K={temperature} " in header
            rows = []
            for _ in range(count):
                row = next(source)
                if keep:
                    rows.append(row.split(maxsplit=4)[:4])
            if keep:
                lattice = re.search(r'Lattice="([^"]+)"', header).group(1)
                cell = np.fromstring(lattice, sep=" ").reshape(3, 3)
                yield np.array([r[0] for r in rows]), np.array([r[1:] for r in rows], float), cell


def distances(positions, cell, cutoff):
    inverse = np.linalg.inv(cell)
    if 2 * cutoff >= min(1 / np.linalg.norm(inverse, axis=0)):
        raise ValueError("This census assumes one periodic image within each cutoff")
    frac = positions @ inverse
    delta = frac[:, None] - frac
    delta = (delta - np.rint(delta)) @ cell
    return np.einsum("ijk,ijk->ij", delta, delta)


def summarize(species, d2, water, radius, skin):
    result = Counter()
    result["atoms"] = len(species)
    masks = {s: np.flatnonzero(species == s) for s in np.unique(species)}

    def contacts(a, b, cutoff):
        return d2[np.ix_(masks[a], masks[b])] < (cutoff + skin) ** 2

    base = 2.4 if water else 4.2
    result["base_pairs"] = int(np.count_nonzero(np.triu(d2 < (base + skin) ** 2, 1)))
    if water:
        axes = np.triu(contacts("O", "O", radius), 1)
        i, j = np.nonzero(axes)
        arms = contacts("O", "H", 1.48)
        result["short_bonds"] = int(arms.sum())
        degree = arms.sum(axis=1)
        support = degree[i] + degree[j]
        result["undercoordinated_axes"] = int(np.count_nonzero((degree[i] < 2) | (degree[j] < 2)))
        result["base_bends"] = int(np.sum(degree * (degree - 1) // 2))
    else:
        i, j = np.nonzero(contacts("Ti", "Sr", radius))
        tio = contacts("Ti", "O", 2.50)
        result["short_bonds"] = int(tio.sum())
        sro = contacts("Sr", "O", 3.25)
        support = np.count_nonzero(tio[i] & sro[j], axis=1)
        ti_degree, o_degree = tio.sum(axis=1), tio.sum(axis=0)
        result["undercoordinated_axes"] = int(np.count_nonzero(support < 2))
        result["base_bends"] = int(sum(np.sum(d * (d - 1) // 2) for d in (ti_degree, o_degree)))
    result["axes"] = len(i)
    result["arms"] = int(support.sum())
    result["roles"] = 2 * len(i) + int(support.sum())
    return result


def main():
    output = []
    for label, (path, temperature) in SOURCES.items():
        water = label.startswith("water")
        radii = [4.5, 5.5] if water else [3.9]
        totals = {(r, skin): Counter() for r in radii for skin in (0.0, 0.25)}
        nframes = 0
        for species, positions, cell in frames(ROOT / path, temperature):
            nframes += 1
            d2 = distances(positions, cell, max(4.2, *radii) + 0.25)
            for (r, skin), total in totals.items():
                total.update(summarize(species, d2, water, r, skin))
        for (r, skin), total in totals.items():
            row = dict(sample=label, frames=nframes, axis_A=r, skin_A=skin)
            for field in ("axes", "short_bonds", "arms", "roles", "base_pairs", "base_bends"):
                row[field + "_per_atom"] = round(total[field] / total["atoms"], 4)
            row["undercoordinated_axis_fraction"] = round(total["undercoordinated_axes"] / total["axes"], 4)
            output.append(row)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
