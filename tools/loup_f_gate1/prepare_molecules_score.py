#!/usr/bin/env python3
"""Score native evalB.xyz force CSVs against pinned rMD17, or swap A/B.

  python3 prepare_molecules_score.py --raw raw --held B adapted.csv zero.csv
  # Requires NumPy and ASE (compare_forces).

For zero-shot models both folds are novel; do not count the second group again
when merging reciprocal runs. Use only the first two blocks for statistics;
the last is an identical molecule in a large periodic box, not new evidence.

For the post-hoc azobenzene diagnostic use evalA frames 256:512, with i,j
the two N atoms. Project (F_i - F_j)/2 onto (r_i - r_j)/|r_i - r_j|; the
signed error is prediction minus reference (positive = more outward).
Both SSE shares divide by the full 1,280-frame A Cartesian error sum.
"""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from compare_forces import COLUMNS, statistics
from prepare_molecules import FOLDS, KCAL_MOL_TO_EV, SIZES, sources


def reference(paths, held):
    groups = []
    count = SIZES["test"]
    for fold in (held, "B" if held == "A" else "A"):
        for name in FOLDS[fold]:
            with np.load(paths[name, "test"], allow_pickle=False) as data:
                z = data["nuclear_charges"]
                f = data["forces"][:count] * KCAL_MOL_TO_EV
            groups.append((fold, name, z, f))
    return groups


def score(path, groups):
    with path.open() as stream:
        if stream.readline().strip() != "# zbl=2" or stream.readline().strip() != COLUMNS:
            raise ValueError(f"not a native K5 force file: {path}")
        rows = np.loadtxt(stream, delimiter=",")
    if not np.isfinite(rows).all() or rows.shape[1] != 9:
        raise ValueError(f"invalid force rows: {path}")
    start = frame = 0
    held = groups[0][0]
    results = []
    for fold, name, z, forces in groups:
        count, n, _ = forces.shape
        end = start + n * count
        data = rows[start:end].reshape(count, n, 9)
        if not (np.all(data[:, :, 0] == np.arange(frame, frame + count)[:, None])
                and np.all(data[:, :, 1] == np.arange(n)) and np.all(data[:, :, 2] == z)
                and np.allclose(data[:, :, 3:6], forces, atol=1e-12, rtol=0)):
            raise ValueError(f"{path}: {name} rows do not match rMD17 split 01")
        results.append((fold, name, start, end))
        start = end
        frame += count
    split = next(i for fold, _, i, _ in results if fold != held)
    vacuum = rows[start:]
    if (len(vacuum) != split or not np.array_equal(vacuum[:, 0], rows[:split, 0] + frame)
            or not np.array_equal(vacuum[:, 1:6], rows[:split, 1:6])):
        raise ValueError(f"{path}: missing or misaligned periodic replica")
    err = rows[:start, 6:] - rows[:start, 3:6]
    for fold, name, i, j in results + [(held, "all", 0, split), (groups[-1][0], "all", split, start)]:
        parity = ""
        if fold == held:
            parity = np.abs(vacuum[i:j, 6:] - rows[i:j, 6:]).max()
        ref = rows[i:j, 3:6]
        yield dict(predictions=path.name, fold=fold, molecule=name,
                   reference_RMS_meV_A=1000 * np.sqrt(np.mean(ref * ref)),
                   **statistics(ref, err[i:j]), max_box_delta_eV_A=parity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--held", required=True, choices=FOLDS)
    parser.add_argument("predictions", nargs="+", type=Path)
    args = parser.parse_args()
    paths, _ = sources(args.raw, download=False)
    groups = reference(paths, args.held)
    writer = None
    for path in args.predictions:
        for row in score(path, groups):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
