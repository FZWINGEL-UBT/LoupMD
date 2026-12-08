"""Reproduce the geometry-only, weight-only s21n20 C1 projection control."""

import argparse
from pathlib import Path
import re
import numpy as np
from shared_oxygen import frames


def radial(radii, cutoff):
    s = (radii / cutoff) ** 2
    envelope = (1-s) ** 3 * (1+3*s+6*s*s)
    denvelope = -30 * s**2 * (1-s)**2 * 2 * radii / cutoff**2
    basis = np.polynomial.chebyshev.chebvander(2*s-1, 3)
    derivative = np.column_stack([
        np.polynomial.chebyshev.chebval(2*s-1, np.polynomial.chebyshev.chebder(unit))
        for unit in np.eye(4)
    ]) * (4*radii/cutoff**2)[:, None]
    return envelope[:, None] * basis, denvelope[:, None] * basis + envelope[:, None] * derivative


def normalized_gram(radii, cutoff):
    basis, derivative = radial(radii, cutoff)
    gram = basis.T @ basis + 0.25**2 * (derivative.T @ derivative)
    return gram / np.trace(gram)


def recondition(source, train, output):
    header, parameters = source.read_text().split("\nparams ")
    count, text = parameters.split("\n", 1)
    weights = np.fromstring(text, sep=" ")
    cutoff = float(re.search(r"^opt rc1 (.*)$", header, re.MULTILINE)[1])
    samples = {(1,1): [], (1,2): [], (2,2): []}
    for species, positions, lattice, _, _ in frames(train, 1):
        i, j = np.triu_indices(len(species), 1)
        mask = (species[i] != 0) & (species[j] != 0)
        i, j = i[mask], j[mask]
        delta = positions[i] - positions[j]
        delta -= np.rint(delta @ np.linalg.inv(lattice)) @ lattice
        radii = np.linalg.norm(delta, axis=1)
        low, high = np.minimum(species[i],species[j]), np.maximum(species[i],species[j])
        for pair in samples:
            samples[pair].extend(radii[(radii < cutoff) & (low == pair[0]) & (high == pair[1])])
    projections = {}
    for pair, observed in samples.items():
        cold = normalized_gram(np.asarray(observed), cutoff)
        start = 2.2 if pair == (1,2) else 2.45
        short = normalized_gram(np.linspace(start, min(observed), 121), cutoff)
        projections[pair] = np.linalg.solve(cold + 1e-2 * short + 1e-13 * np.eye(4), cold)
    for name in ("C1_0", "C1_1"):
        off, nrow, ncol = map(int, re.search("^" + name + r" (\d+) (\d+) (\d+)$", header, re.MULTILINE).groups())
        block = weights[off:off+nrow*ncol].reshape(3, nrow//12, 4, ncol)
        for i in (1,2):
            for j in (1,2):
                block[i,j] = projections[tuple(sorted((i,j)))] @ block[i,j]
    output.write_text(header + "\nparams " + count + "\n" + "\n".join("%.17g" % w for w in weights) + "\n", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "train", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    recondition(args.source, args.train, args.output)
