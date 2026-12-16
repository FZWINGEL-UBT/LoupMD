#!/usr/bin/env python3
r"""Prepare two reciprocal, molecule-disjoint rMD17 folds for native K5 (NumPy).

Christensen & von Lilienfeld, arXiv:2007.09593 (revised MD17), data DOI
10.6084/m9.figshare.12672038.v4. Author splits: https://github.com/andersx/rmd17-npz
(CC0-1.0). Use ONLY recalculated PBE/def2-SVP labels. These neutral organics
are treated as closed-shell; the files contain no spin or charge annotations.
This is not OMol or a standard per-molecule rMD17 benchmark. Time-correlated
conformers are not independent replicates.

From tools/loup_f_gate1 (fresh data directory; omit --download if cached):

  python3 prepare_molecules.py --raw raw --outdir data --download
  # Train on A, score B; swap for the other fold. Repeat with seeds 42..44.
  train=A; held=B; seed=42; parent=joint42.loupf
  init=(--init-trunk "$parent" --init-head rmd17=matpes)  # scratch: init=(--pair-noise 0.1)
  bin/loup_f_train --train-head rmd17=data/train$train.xyz --s1-kind 1 --s1-regime 1 \
    --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 --basis-r2 1 --warp1 0 \
    --warp2 0 --zbl 2 --rc1 4.2 --rc2 5.2 --H1 64 --H-exp 16 --k2 5 --epochs 64 \
    --batch 16 --eval-every 64 --soap-refresh 10 --lr 0.003 --lr-final 0.0001 \
    --ema 0.98 --wE 1 --wF 20 --wS 0 --seed "$seed" --timing "${init[@]}" --save-ckpt final.loupf
  bin/loup_f_train --load-ckpt final.loupf --valid-head rmd17=data/held$held.xyz \
    --test-head rmd17=data/held$train.xyz --epochs 0
  bin/loup_f_forces final.loupf rmd17 data/eval$held.xyz > adapted.csv
  bin/loup_f_forces "$parent" matpes data/eval$held.xyz > zero.csv  # also omat24
  python3 prepare_molecules_score.py --raw raw --held "$held" adapted.csv zero.csv

Use final EMA only. In evalB, frames 0:1280 are B (new molecules), 1280:2560
are A (new conformers only), and 2560:3840 repeat B in a periodic vacuum
box for a no-images check. Reverse A/B for evalA. Each molecule occupies
256 consecutive frames in the order below. Pool Cartesian components, not
frame RMSEs. Absolute energy errors are meaningful only on the adapted
PBE/def2-SVP heads with train-only e0, never on the two solid-state heads.
"""

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np


REVISION = "4f6bb0a186822c90d47cd98b7a27991fe0b3173b"
BASE_URL = f"https://raw.githubusercontent.com/andersx/rmd17-npz/{REVISION}/rmd17-npz"
# SHA256 of newline-terminated, lower-case SHA256s in filename order.
SOURCE_SHA256 = "79cacfb3f483ed1da3d30989089ad48f8e9f1b878813c1aa17aac0c71a3af27d"
FOLDS = {
    "A": ("aspirin", "azobenzene", "benzene", "ethanol", "uracil"),
    "B": ("malonaldehyde", "naphthalene", "paracetamol", "salicylic", "toluene"),
}
ELEMENTS = {1: "H", 6: "C", 7: "N", 8: "O"}
# Thermochemical kcal, exact SI N_A and elementary charge.
KCAL_MOL_TO_EV = 4184 / (6.02214076e23 * 1.602176634e-19)
SIZES = {"train": 192, "test": 256}


def sources(raw, download):
    paths = {(name, split): raw / f"rmd17_{name}_{split}_01.npz"
             for group in FOLDS.values() for name in group for split in SIZES}
    if download:
        raw.mkdir(parents=True, exist_ok=True)
        for path in paths.values():
            if not path.exists():
                with urlopen(f"{BASE_URL}/{path.name}", timeout=60) as response:
                    path.write_bytes(response.read())
    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest()
               for key, path in sorted(paths.items())}
    if hashlib.sha256(("\n".join(digests.values()) + "\n").encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"rMD17 split 01 file mismatch; use author revision {REVISION}")
    return paths, digests


def write_molecule(path, count, output):
    with np.load(path, allow_pickle=False) as data:
        z = data["nuclear_charges"]
        xyz = data["coords"][:count]
        e = data["energies"][:count] * KCAL_MOL_TO_EV
        f = data["forces"][:count] * KCAL_MOL_TO_EV
        ids = data["old_indices"][:count]
    symbols = [ELEMENTS[k] for k in z]
    if (xyz.shape != (count, len(z), 3) or f.shape != xyz.shape or e.shape != (count,)
            or not all(np.isfinite(a).all() for a in (xyz, e, f)) or len(set(ids)) != count):
        raise ValueError(f"invalid conformers in {path}")
    # Any nonzero image differs in at least one axis by >= box - span > max(rc1, rc2).
    if 40 - np.ptp(xyz, axis=1).max() <= 5.2:
        raise ValueError(f"insufficient vacuum for K5 parity probe in {path}")
    for pos, energy, forces in zip(xyz, e, f, strict=True):
        output.write(f'{len(z)}\nProperties=species:S:1:pos:R:3:forces:R:3 pbc="F F F" energy={energy:.17g}\n')
        for symbol, r, force in zip(symbols, pos, forces, strict=True):
            output.write(symbol + " " + " ".join(f"{v:.17g}" for v in (*r, *force)) + "\n")
    return [symbols.count(sym) for sym in ELEMENTS.values()], set(ids)


def main():
    parser = argparse.ArgumentParser(description="Prepare rMD17 split 01 whole-molecule folds")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--download", action="store_true", help="fetch missing train/test NPZs (~22 MB total)")
    args = parser.parse_args()
    paths, digests = sources(args.raw, args.download)
    out = args.outdir
    out.mkdir(parents=True)
    compositions = set()
    with (out / "sources.csv").open("w", newline="") as manifest:
        writer = csv.writer(manifest, lineterminator="\n")
        writer.writerow(("fold", "molecule", "H", "C", "N", "O", "file", "rows_from_zero", "sha256"))
        for fold, group in FOLDS.items():
            counts = []
            with (out / f"train{fold}.xyz").open("w", newline="\n") as train, \
                    (out / f"held{fold}.xyz").open("w", newline="\n") as held:
                for name in group:
                    rows = []
                    for split, stream in (("train", train), ("test", held)):
                        key = name, split
                        count = SIZES[split]
                        comp, ids = write_molecule(paths[key], count, stream)
                        writer.writerow((fold, name, *comp, paths[key].name, count, digests[key]))
                        rows.append((comp, ids))
                    (comp, train_ids), (other, test_ids) = rows
                    if train_ids & test_ids or comp != other or tuple(comp) in compositions:
                        raise ValueError(f"unexpected composition or reused conformers: {name}")
                    compositions.add(tuple(comp))
                    counts.append(comp)
            if np.linalg.matrix_rank(counts) != len(ELEMENTS):
                raise ValueError(f"rank-deficient elemental reference fit in {fold}")
    for fold, other in (("A", "B"), ("B", "A")):
        with (out / f"eval{fold}.xyz").open("wb") as dst:
            for group in (fold, other):
                with (out / f"held{group}.xyz").open("rb") as src:
                    shutil.copyfileobj(src, dst)
            with (out / f"held{fold}.xyz").open("rb") as src:
                for line in src:
                    dst.write(line.replace(b'pbc="F F F"', b'Lattice="40 0 0 0 40 0 0 0 40" pbc="T T T"'))


if __name__ == "__main__":
    main()
