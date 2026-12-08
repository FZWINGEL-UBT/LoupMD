"""Check six relative atomic displacements and six homogeneous strains on recorded hot frames."""

import argparse
import gzip
import json
from pathlib import Path
import re
import numpy as np

STEP = 1e-5
HERE = Path(__file__).resolve().parent


def prepare(case, folder):
    oxygen = case == "s21n20-oo"
    source = "fd-oxygen-frame.xyz.gz" if oxygen else "fd-cation-frame.xyz.gz"
    with gzip.open(HERE / source, "rt", encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    header = lines[1]
    atoms = [row.split() for row in lines[2:]]
    cell = np.fromstring(re.search(r'Lattice="([^"]+)', header)[1], sep=" ").reshape(3, 3)
    positions = np.asarray([atom[1:4] for atom in atoms], dtype=float)
    types = np.asarray([atom[0] for atom in atoms])
    mask = types == "O" if oxygen else types != "O"
    i, j = np.nonzero(np.triu(mask[:, None] & mask[None, :], 1))
    delta = positions[j] - positions[i]
    delta -= np.rint(delta @ np.linalg.inv(cell)) @ cell
    thresholds = 2.12 if oxygen else np.where(types[i] != types[j], 2.80, np.where(types[i] == "Ti", 3.44, 3.23))
    depth = thresholds - np.linalg.norm(delta, axis=1)
    directions = []
    for pair in (np.argmax(depth), np.argmin(np.abs(depth - 0.10))):
        for axis in range(3):
            direction = np.zeros_like(positions)
            direction[i[pair], axis] = 1
            direction[j[pair], axis] = -1
            directions.append(direction)
    strains = []
    for a in range(3):
        for b in range(a, 3):
            strain = np.zeros((3, 3))
            strain[a, b] += 0.5
            strain[b, a] += 0.5
            strains.append(strain)

    def frame(lattice, coordinates):
        lattice_text = 'Lattice="' + " ".join(format(v, ".17g") for v in lattice.ravel()) + '"'
        output = [str(len(atoms)), re.sub(r'Lattice="[^"]+"', lattice_text, header)]
        for row, point in zip(atoms, coordinates):
            output.append(" ".join([row[0], *(format(v, ".17g") for v in point), *row[4:]]))
        return output

    frames = frame(cell, positions)
    for direction in directions:
        for sign in (-1, 1):
            frames.extend(frame(cell, positions + sign * STEP * direction))
    for strain in strains:
        for sign in (-1, 1):
            transform = np.eye(3) + sign * STEP * strain
            frames.extend(frame(cell @ transform, positions @ transform))
    (folder / "test.xyz").write_text("\n".join(frames) + "\n", encoding="utf-8")
    np.savez(folder / "directions.npz", directions=directions, strains=strains)


def score(folder):
    with np.load(folder / "directions.npz") as data:
        directions, strains = data["directions"], data["strains"]
    n = directions.shape[1]
    raw = np.fromfile(folder / "prediction.f64").reshape(1 + 2 * (len(directions) + len(strains)), 1 + 3*n + 9)
    central = (raw[2::2, 0] - raw[1::2, 0]) / (2 * STEP)
    analytic_dx = -np.einsum("nik,ik->n", directions, raw[0, 1:1+3*n].reshape(n, 3))
    analytic_strain = np.einsum("nab,ab->n", strains, raw[0, -9:].reshape(3, 3))
    error = {"max_force_direction_eV_A": float(np.max(np.abs(central[:len(directions)] - analytic_dx))),
             "max_virial_eV": float(np.max(np.abs(central[len(directions):] - analytic_strain)))}
    print(json.dumps(error, indent=2))
    if error["max_force_direction_eV_A"] > 1e-5 or error["max_virial_eV"] > 1e-4:
        raise SystemExit("Finite differences exceed the fixture tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("case", choices=["s21n20-cation", "s21n20-oo"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(args.case, args.folder)
    else:
        score(args.folder)
