#!/usr/bin/env python3
"""Stage extra pure O-Ti MatPES TRAIN geometries with native MH-1 teacher labels.

Selects the next unique tier-2 (chemsys exactly "O-Ti") TRAIN rows after the
already-staged DFT slice (train32 + validation16, excluded by matpes_id and
geometry hash), strips ALL DFT labels, and labels the bare geometries with
the official MH-1 `omat_pbe` head through the native `loupmd` engine
(`lm.load(...).engine_for(...).evaluate(...)`, libloupmd.so, zero PyTorch,
no `.model` file). Output extxyz carries ASE `energy`/`forces`/`stress`
(voigt xx yy zz yz xz xy, eV/Angstrom^3, full off-diagonals) holding TEACHER
values plus the preserved `matpes_id`. DFT values are kept only in a local
sidecar JSON for post-hoc teacher-vs-DFT comparison (never in the xyz).

Requirements: `select` needs a venv with `pyarrow` (exclusion xyz files are
parsed manually); `label` needs `ase` + the `loupmd` python package.
`label` additionally requires env `LOUP_LIB` pointing at an existing native
`libloupmd.so` build and the `loupmd` python package; GPU execution must run
under the local_gpu.py queue (local) or a strict-idle guarded workstation.

Usage:
  prepare_matpes_teacher.py select --raw-dir DIR --exclude-xyz F1 F2 \
      --outdir DIR [--n-train 16 --n-valid 6]
  LOUP_LIB=/path/libloupmd.so prepare_matpes_teacher.py label \
      --bundle /path/mace-mh-1_8_22_38_<hash>.loup --head omat_pbe \
      --indir DIR --outdir DIR

`select` writes geometry-only train16.xyz/valid6.xyz + dft_sidecar.json +
selection.json; `label` reads those and writes teacher-labelled
train16.xyz/valid6.xyz + provenance.json. Split: first 16 selected rows ->
train16, next 6 -> valid6 (both from TRAIN; train/valid disjoint by id and
geometry hash). Screen data only -- keep out of git.
"""

import argparse
import hashlib
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_matpes import (KBAR_TO_EV_A3, PINNED_SHA, REPO, geom_hash,
                            stress_kbar_to_ase, tier_of)

COLS = ["matpes_id", "functional", "mp_id", "formula_pretty", "chemsys",
        "nsites", "lattice", "pbc", "species", "positions", "forces",
        "energy", "stress"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finite(vals):
    return all(math.isfinite(float(v)) for v in vals)


def exclusion_sets(xyz_paths):
    # Manual extxyz parse: staged DFT files carry voigt-6 stress strings
    # that ASE's reader rejects (expects a 9-vector). Only species,
    # positions and matpes_id are needed for exclusion.
    import re
    ids, hashes = set(), set()
    for path in xyz_paths:
        with open(path) as fh:
            lines = fh.read().splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            n = int(lines[i]); comment = lines[i + 1]; i += 2
            m = re.search(r"matpes_id=(\S+)", comment)
            if m:
                ids.add(m.group(1))
            species, positions = [], []
            for j in range(n):
                tok = lines[i + j].split()
                species.append(tok[0])
                positions.append([float(tok[1]), float(tok[2]), float(tok[3])])
            i += n
            hashes.add(geom_hash({"species": species,
                                  "positions": positions}))
    return ids, hashes


def select(args):
    import pyarrow.parquet as pq
    ex_ids, ex_hashes = exclusion_sets(args.exclude_xyz)
    want = args.n_train + args.n_valid
    pf = pq.ParquetFile(os.path.join(args.raw_dir, "train.parquet"))
    total = pf.metadata.num_rows
    selected, seen_ids, seen_hashes = [], set(), set()
    scanned = tier2_seen = 0
    stop = False
    for batch in pf.iter_batches(batch_size=4096, columns=COLS):
        if stop:
            break
        for row in batch.to_pylist():
            scanned += 1
            if tier_of(row["chemsys"]) != 2:
                continue
            tier2_seen += 1
            if row.get("functional") not in (None, "PBE"):
                continue
            gh = geom_hash(row)
            if (str(row["matpes_id"]) in ex_ids or gh in ex_hashes
                    or row["matpes_id"] in seen_ids or gh in seen_hashes):
                continue
            if not finite(v for p in row["positions"] for v in p):
                continue
            seen_ids.add(row["matpes_id"])
            seen_hashes.add(gh)
            selected.append((scanned - 1, row, gh))
            if len(selected) >= want:
                stop = True
                break
    if len(selected) < want:
        raise SystemExit(f"ERROR: only {len(selected)} new O-Ti rows after "
                         f"exclusions within {scanned} scanned rows (need {want})")
    os.makedirs(args.outdir, exist_ok=True)
    groups = {"train16": selected[:args.n_train],
              "valid6": selected[args.n_train:args.n_train + args.n_valid]}
    sidecar, prov_sel = {}, []
    for name, rows in groups.items():
        path = os.path.join(args.outdir, f"{name}.xyz")
        with open(path, "w") as fh:
            for off, row, gh in rows:
                lattice = " ".join(repr(float(v)) for v in row["lattice"])
                pbc = " ".join("T" if b else "F" for b in row["pbc"])
                fh.write(f"{len(row['species'])}\n")
                fh.write(
                    f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 '
                    f'matpes_id={row["matpes_id"]} mp_id={row.get("mp_id")} '
                    f'formula_pretty="{row.get("formula_pretty")}" '
                    f'chemsys=O-Ti functional=PBE split=train-extra '
                    f'source={REPO}@{PINNED_SHA} pbc="{pbc}"\n')
                for sp, p in zip(row["species"], row["positions"]):
                    fh.write(f"{sp} {float(p[0]):.8f} {float(p[1]):.8f} "
                             f"{float(p[2]):.8f}\n")
                sidecar[str(row["matpes_id"])] = {
                    "energy_eV": float(row["energy"]),
                    "forces_eV_A": [[float(v) for v in f] for f in row["forces"]],
                    "stress_eV_A3_voigt": stress_kbar_to_ase(row["stress"]),
                    "group": name}
                prov_sel.append({"group": name, "row_offset": off,
                                 "matpes_id": row["matpes_id"],
                                 "mp_id": row.get("mp_id"),
                                 "formula_pretty": row.get("formula_pretty"),
                                 "nsites": row["nsites"], "geom_sha256": gh})
    with open(os.path.join(args.outdir, "dft_sidecar.json"), "w") as fh:
        json.dump(sidecar, fh, indent=1)
    prov = {"rule": "next unique tier2 (chemsys==O-Ti) TRAIN rows in file "
                    "order after excluding staged DFT ids/geometries; "
                    "dedup by id+geom hash within selection",
            "pinned_sha": PINNED_SHA, "dataset": REPO, "config": "PBE",
            "rows_scanned_until_stop": scanned, "num_rows_total": total,
            "tier2_seen_until_stop": tier2_seen,
            "n_excluded_ids": len(ex_ids), "n_excluded_hashes": len(ex_hashes),
            "n_selected": len(selected),
            "train_valid_id_overlap": sorted(
                {r[1]["matpes_id"] for r in groups["train16"]} &
                {r[1]["matpes_id"] for r in groups["valid6"]}),
            "selected": prov_sel}
    with open(os.path.join(args.outdir, "selection.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    print(f"selected={len(selected)} scanned={scanned}/{total} "
          f"tier2_seen={tier2_seen} excluded_ids={len(ex_ids)}")
    print(f"wrote geometry-only {{train16,valid6}}.xyz + dft_sidecar.json "
          f"+ selection.json in {args.outdir}")
    return 0


def voigt6(sarr):
    import numpy as np
    a = np.asarray(sarr, dtype=float).ravel().tolist()
    if len(a) == 6:
        return a
    if len(a) == 9:  # row-major 3x3 -> ASE voigt xx yy zz yz xz xy
        return [a[0], a[4], a[8], a[5], a[2], a[1]]
    raise ValueError(f"unexpected stress size {len(a)}")


def label(args):
    loup_lib = os.environ.get("LOUP_LIB")
    if not loup_lib or not os.path.isfile(loup_lib):
        raise SystemExit("ERROR: native labeler blocked: LOUP_LIB must "
                         "point to an existing libloupmd.so")
    bundle_sha = sha256_file(args.bundle)
    from ase.io import read
    import loupmd
    ff = loupmd.load(args.bundle, head=args.head)
    lib_path = loupmd.library_path()
    sidecar = {}
    sc_path = os.path.join(args.indir, "dft_sidecar.json")
    if os.path.isfile(sc_path):
        sidecar = json.load(open(sc_path))
    os.makedirs(args.outdir, exist_ok=True)
    stats = {"n_frames": 0, "frames_nonzero_offdiag_stress": 0,
             "max_abs_dE_vs_dft": 0.0, "rms_dF_vs_dft": 0.0}
    sq_df, n_df = 0.0, 0
    prov_frames = []
    for name in ("train16", "valid6"):
        frames = read(os.path.join(args.indir, f"{name}.xyz"), index=":")
        out_path = os.path.join(args.outdir, f"{name}.xyz")
        with open(out_path, "w") as fh:
            for atoms in frames:
                if atoms.calc is not None:
                    raise SystemExit("ERROR: ASE calculator leakage on "
                                     f"input frame {atoms.info.get('matpes_id')}")
                mid = str(atoms.info["matpes_id"])
                eng = ff.engine_for(atoms, skin=0.5)
                en, frc, sarr = eng.evaluate(atoms.positions,
                                             atoms.cell.array,
                                             compute_stress=True)
                s6 = voigt6(sarr)
                if not (math.isfinite(float(en)) and finite(s6)
                        and finite(v for f in frc for v in f)):
                    raise SystemExit(f"ERROR: non-finite teacher label {mid}")
                stats["n_frames"] += 1
                if any(abs(s6[i]) > 0 for i in (3, 4, 5)):
                    stats["frames_nonzero_offdiag_stress"] += 1
                if mid in sidecar:
                    d = sidecar[mid]
                    stats["max_abs_dE_vs_dft"] = max(
                        stats["max_abs_dE_vs_dft"],
                        abs(float(en) - d["energy_eV"]))
                    for ft, fd in zip(frc, d["forces_eV_A"]):
                        for vt, vd in zip(ft, fd):
                            sq_df += (float(vt) - float(vd)) ** 2
                            n_df += 1
                lattice = " ".join(repr(float(v)) for v in atoms.cell.array.ravel())
                stress = " ".join(f"{v:.10g}" for v in s6)
                pbc = " ".join("T" if b else "F" for b in atoms.pbc)
                fh.write(f"{len(atoms)}\n")
                fh.write(
                    f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3 '
                    f'energy={float(en)!r} stress="{stress}" '
                    f'matpes_id={mid} teacher_head={args.head} '
                    f'teacher_bundle_sha256={bundle_sha} split=train-extra-{name} '
                    f'source={REPO}@{PINNED_SHA} pbc="{pbc}"\n')
                for sp, p, f in zip(atoms.get_chemical_symbols(),
                                    atoms.positions, frc):
                    fh.write(f"{sp} {float(p[0]):.8f} {float(p[1]):.8f} "
                             f"{float(p[2]):.8f} {float(f[0]):.8f} "
                             f"{float(f[1]):.8f} {float(f[2]):.8f}\n")
                prov_frames.append({"group": name, "matpes_id": mid})
        print(f"{name}: {len(frames)} teacher-labelled frames")
    stats["rms_dF_vs_dft"] = math.sqrt(sq_df / n_df) if n_df else None
    prov = {"bundle": os.path.abspath(args.bundle),
            "bundle_sha256": bundle_sha, "head": args.head,
            "loup_lib_env": loup_lib, "library_path": str(lib_path),
            "pinned_matpes_sha": PINNED_SHA,
            "kbar_factor_applied_to_teacher": False,
            "teacher_stress_units": "eV/Angstrom^3 (ASE voigt)",
            "selection": os.path.join(args.indir, "selection.json"),
            "stats": stats, "frames": prov_frames}
    with open(os.path.join(args.outdir, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    print(f"stats={stats}")
    print(f"wrote teacher {{train16,valid6}}.xyz + provenance.json in {args.outdir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("select", help="next unique O-Ti TRAIN geometries, DFT labels stripped")
    ps.add_argument("--raw-dir", required=True, help="dir holding train.parquet")
    ps.add_argument("--exclude-xyz", nargs="+", required=True,
                    help="staged DFT xyz files whose ids/geometries are excluded")
    ps.add_argument("--outdir", required=True)
    ps.add_argument("--n-train", type=int, default=16)
    ps.add_argument("--n-valid", type=int, default=6)
    ps.set_defaults(fn=select)
    pl = sub.add_parser("label", help="native MH-1 omat_pbe labelling (LOUP_LIB required)")
    pl.add_argument("--bundle", required=True, help="MH-1 .loup bundle path")
    pl.add_argument("--head", default="omat_pbe")
    pl.add_argument("--indir", required=True, help="select-mode output dir")
    pl.add_argument("--outdir", required=True)
    pl.set_defaults(fn=label)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
