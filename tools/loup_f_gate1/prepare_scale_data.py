#!/usr/bin/env python3
"""Stage a larger stratified MatPES PBE training set (CPU-only, no torch).

Selects 4096 train + 512 validation frames from the pinned MatPES PBE
parquet caches (native splits respected; validation rows come only from
the validation split), with nested representative prefixes train512 /
valid128. Broadly diverse across elements, system sizes and compositions
via round-robin over (element-count class x size bucket) strata in file
order over the FULL eligible pool; the primary split is that stratified
order truncated at the quota (no filtering for rare validation element
pairs -- OOD pairs are allowed and reported). Guarantees, fatal if
unmet: train4096 and nested train512 both cover every Z present in the
selected validation set (Z-only swaps from the stratified reserve, then
within-selection swaps for the nested prefix; swaps logged). Parent
material (mp_id) groups are disjoint across splits. Labels and units
are identical to prepare_matpes.py (ASE extxyz, stress converted
kbar -> eV/Angstrom^3, Voigt order unchanged); no mixing of label
conventions. Positions are wrapped into the home cell (the trainer
requires wrapped coordinates).

Eligibility exclusions (logged in the manifest): >cap atoms, Z outside
the trainer range 1..89, non-finite values (including lattice), non-
periodic cells, absurd cell volume per atom, extreme energy/force/
stress tails, duplicate matpes_id or canonical wrapped-geometry hash
(includes lattice; atom-order and lattice-translation independent),
and ultrashort pairs. The scan-stage distance screen is a nearest-
image upper bound (conservative: below-threshold rows are definitely
excluded); every SELECTED record is then re-checked with ASE proper
MIC distances and violators are backfilled from the reserve, so the
written files satisfy the minimum-distance floor under ASE MIC (the
scan screen is never claimed as an exact triclinic minimum). Test
splits are never read.

Requirements: a venv with pyarrow + numpy + ase.
Kaplan et al., MatPES, arXiv:2503.04070; dataset materialyze/matpes,
config pbe, pinned sha d989f232ca2cf792b2aecdfa5d0086a81bc71f20 (v2025.3).

Usage:
  prepare_scale_data.py select --raw-dir DIR --outdir DIR \
      [--exclude-xyz F ...] [--n-train 4096 --n-valid 512 \
       --n-train-nested 512 --n-valid-nested 128 --max-atoms 32]
  prepare_scale_data.py verify --outdir DIR
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_matpes import PINNED_SHA, REPO, row_to_extxyz, stress_kbar_to_ase

COLS = ["matpes_id", "functional", "mp_id", "formula_pretty", "chemsys",
        "nsites", "lattice", "pbc", "species", "positions", "forces",
        "energy", "stress"]
Z_RANGE = (1, 89)  # confirmed native trainer species range (inclusive)
MIN_VOL_PER_ATOM = 2.0        # Angstrom^3/atom floor (absurd-cell guard)
MAX_E_PER_ATOM = 50.0         # eV/atom tail guard
MAX_FORCE = 25.0              # eV/Angstrom tail guard
MAX_STRESS = 1.0              # eV/Angstrom^3 (~160 GPa) tail guard


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nz(v):
    v = float(v)
    return 0.0 if round(v, 6) == 0 else v  # avoid "-0.000000" splits


def wrap_positions(positions, lattice):
    """Wrap fractional coordinates into [0,1) (home cell), return cartesian."""
    import numpy as np
    cell = np.asarray(lattice, dtype=float).reshape(3, 3)
    pos = np.asarray(positions, dtype=float)
    frac = pos @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def min_pair_distance_upper(positions, lattice):
    """Nearest-integer MIC distance: an UPPER bound on the true minimum
    (used only as a conservative scan screen; see module docstring)."""
    import numpy as np
    cell = np.asarray(lattice, dtype=float).reshape(3, 3)
    pos = np.asarray(positions, dtype=float)
    frac = pos @ np.linalg.inv(cell)
    d = frac[:, None, :] - frac[None, :, :]
    d -= np.floor(d + 0.5)
    cart = d @ cell
    dist = np.sqrt((cart ** 2).sum(-1))
    n = len(pos)
    if n < 2:
        return math.inf
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].min())


def ase_min_distance(species, positions, lattice):
    """Proper ASE MIC minimum pairwise distance (selected-record check)."""
    import numpy as np
    from ase import Atoms
    atoms = Atoms(symbols=list(species),
                  positions=np.asarray(positions, dtype=float),
                  cell=np.asarray(lattice, dtype=float).reshape(3, 3),
                  pbc=True)
    d = atoms.get_all_distances(mic=True)
    n = len(atoms)
    if n < 2:
        return math.inf
    iu = np.triu_indices(n, k=1)
    return float(d[iu].min())


def geom_hash(species, wrapped_positions, lattice):
    """Canonical wrapped-geometry hash incl. lattice: atom-order
    independent (entries sorted by species then position), lattice-
    translation independent (positions wrapped by the caller), crystal
    volume encoded via the cell vectors. -0.0 normalised."""
    h = hashlib.sha256()
    h.update(b"|cell|")
    for v in lattice:
        h.update(f"{_nz(v):.6f},".encode())
    h.update(b"|atoms|")
    for sp, p in sorted(zip(species, wrapped_positions),
                        key=lambda t: (t[0], t[1])):
        h.update(sp.encode())
        h.update(",".join(f"{_nz(v):.6f}" for v in p).encode())
    return h.hexdigest()


def exclusion_sets(xyz_paths):
    ids, hashes = set(), set()
    for path in xyz_paths or []:
        lines = open(path).read().splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].strip():
                i += 1
                continue
            n = int(lines[i]); comment = lines[i + 1]; i += 2
            m = re.search(r"matpes_id=(\S+)", comment)
            if m:
                ids.add(m.group(1))
            lm = re.search(r'Lattice="([^"]+)"', comment)
            lattice = [float(v) for v in lm.group(1).split()] if lm else None
            species, pos = [], []
            for j in range(n):
                tok = lines[i + j].split()
                species.append(tok[0])
                pos.append([float(tok[1]), float(tok[2]), float(tok[3])])
            i += n
            if lattice is not None and len(lattice) == 9:
                pos = wrap_positions(pos, lattice).tolist()
                hashes.add(geom_hash(species, pos, lattice))
    return ids, hashes


def size_bucket(n):
    for i, hi in enumerate((5, 12, 20, 32)):
        if n <= hi:
            return i
    return 3


def strata_key(meta):
    return (min(len(meta["zset"]), 5), size_bucket(meta["nsites"]))


def collect_candidates(split, raw_dir, args, global_ids, global_hashes,
                       global_mpids, counter):
    """Pass 1: eligible-row metadata (no positions retained).

    Dedupes within the split (local seen sets) and against the global
    exclusion sets; does not mutate the global sets (caller adds the
    selected rows of one split before collecting the next). Parent
    material (mp_id) groups claimed by an earlier split are excluded.
    """
    import numpy as np
    import pyarrow.parquet as pq
    from ase.data import atomic_numbers as Z
    seen_ids, seen_hashes = set(), set()
    pf = pq.ParquetFile(os.path.join(raw_dir, f"{split}.parquet"))
    cands = []
    scanned = 0
    for batch in pf.iter_batches(batch_size=4096, columns=COLS):
        for row in batch.to_pylist():
            scanned += 1
            mid = str(row["matpes_id"])
            if row.get("functional") not in (None, "PBE"):
                counter["non_pbe"] += 1
                continue
            n = int(row["nsites"])
            if n > args.max_atoms or n < 2:
                counter["size_cap"] += 1
                continue
            zs = [Z[s] for s in row["species"]]
            if any(z < Z_RANGE[0] or z > Z_RANGE[1] for z in zs):
                counter["z_out_of_range"] += 1
                continue
            lat = [float(v) for v in row["lattice"]]
            vals = [row["energy"]] + lat \
                + [v for p in row["positions"] for v in p] \
                + [v for f in row["forces"] for v in f] + list(row["stress"])
            if len(lat) != 9 or not all(math.isfinite(v) for v in vals):
                counter["non_finite"] += 1
                continue
            if not all(bool(b) for b in row["pbc"]):
                counter["non_periodic"] += 1
                continue
            vol = abs(float(np.linalg.det(np.asarray(lat).reshape(3, 3))))
            if vol <= 0 or vol / n < MIN_VOL_PER_ATOM:
                counter["tiny_cell"] += 1
                continue
            if abs(float(row["energy"])) / n > MAX_E_PER_ATOM:
                counter["energy_tail"] += 1
                continue
            if max(abs(float(v)) for f in row["forces"] for v in f) > MAX_FORCE:
                counter["force_tail"] += 1
                continue
            if max(abs(v) for v in stress_kbar_to_ase(row["stress"])) > MAX_STRESS:
                counter["stress_tail"] += 1
                continue
            wrapped = wrap_positions(row["positions"], lat)
            if min_pair_distance_upper(wrapped, lat) < args.min_dist:
                counter["ultrashort_screen"] += 1
                continue
            gh = geom_hash(list(row["species"]), wrapped.tolist(), lat)
            if (mid in seen_ids or gh in seen_hashes
                    or mid in global_ids or gh in global_hashes):
                counter["duplicate"] += 1
                continue
            if row.get("mp_id") is not None and str(row["mp_id"]) in global_mpids:
                counter["mp_parent_overlap"] += 1
                continue
            seen_ids.add(mid)
            seen_hashes.add(gh)
            cands.append({"offset": scanned - 1, "matpes_id": mid,
                          "mp_id": (None if row.get("mp_id") is None
                                    else str(row["mp_id"])),
                          "chemsys": row["chemsys"], "nsites": n,
                          "zset": frozenset(zs), "geom_sha256": gh})
    counter[f"scanned_{split}"] = scanned
    counter[f"eligible_{split}"] = len(cands)
    return cands


def stratified_order(cands, rare_zs):
    """Full deterministic stratified order (round-robin over strata,
    deque popleft; rare-Z-containing rows first within each stratum)."""
    queues = defaultdict(deque)
    for c in cands:
        queues[strata_key(c)].append(c)
    for q in queues.values():
        ordered = sorted(q, key=lambda c: (0 if c["zset"] & rare_zs else 1,
                                           c["offset"]))
        q.clear()
        q.extend(ordered)
    order, keys = [], sorted(queues)
    while any(queues[k] for k in keys):
        for k in keys:
            if queues[k]:
                order.append(queues[k].popleft())
    return order


def z_counter(rows):
    have = Counter()
    for c in rows:
        have.update(c["zset"])
    return have


def ensure_z_coverage(selected, reserve, need_zs, counter):
    """Swap reserve rows in until selected covers need_zs (Z only).
    Fatal if impossible. Returns the (possibly reordered) selection."""
    selected = list(selected)
    have = z_counter(selected)
    used = {c["matpes_id"] for c in selected}
    for z in sorted(need_zs):
        if have[z] > 0:
            continue
        cand = next((c for c in reserve
                     if z in c["zset"] and c["matpes_id"] not in used), None)
        if cand is None:
            raise SystemExit(f"ERROR: no reserve row covers validation Z={z}; "
                             "cannot guarantee train Z coverage")
        drop_idx = next((i for i in range(len(selected) - 1, -1, -1)
                         if all(have[w] >= 5 for w in selected[i]["zset"])),
                        None)
        if drop_idx is None:
            raise SystemExit("ERROR: no droppable train row for Z coverage swap")
        for w in selected[drop_idx]["zset"]:
            have[w] -= 1
        used.discard(selected[drop_idx]["matpes_id"])
        selected[drop_idx] = cand
        used.add(cand["matpes_id"])
        have.update(cand["zset"])
        counter["z_coverage_swaps"] += 1
    missing = [z for z in sorted(need_zs) if have[z] == 0]
    if missing:
        raise SystemExit(f"ERROR: train selection still misses validation Z {missing}")
    return selected


def ensure_prefix_coverage(selected, need_zs, prefix_n, zfreq_all):
    """Swap WITHIN the full selection so the first prefix_n rows cover
    need_zs. Prefers donors carrying the missing Z plus commonly
    occurring Zs (avoid rare-element-only rows entering the prefix)."""
    sel = list(selected)
    for _ in range(len(need_zs) + 2):
        pref = sel[:prefix_n]
        have = z_counter(pref)
        missing = [z for z in sorted(need_zs) if have[z] == 0]
        if not missing:
            return sel
        z = missing[0]
        donors = [i for i in range(prefix_n, len(sel)) if z in sel[i]["zset"]]
        if not donors:
            raise SystemExit(f"ERROR: nested prefix cannot cover Z={z}")
        donors.sort(key=lambda i: (-sum(1 for w in sel[i]["zset"]
                                        if zfreq_all.get(w, 0) >= 20), i))
        donor = donors[0]
        victim = None
        for i in range(prefix_n - 1, -1, -1):
            if all(have[w] >= 2 or w in sel[donor]["zset"]
                   for w in sel[i]["zset"]):
                victim = i
                break
        if victim is None:
            raise SystemExit(f"ERROR: no droppable prefix row for Z={z}")
        sel[victim], sel[donor] = sel[donor], sel[victim]
    raise SystemExit("ERROR: prefix Z coverage repair did not converge")


def fetch_rows(split, raw_dir, wanted_ids):
    """Pass 2: full rows for the selected ids (wrapped positions)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(os.path.join(raw_dir, f"{split}.parquet"))
    got = {}
    for batch in pf.iter_batches(batch_size=4096, columns=COLS):
        for row in batch.to_pylist():
            if str(row["matpes_id"]) in wanted_ids:
                row = dict(row)
                row["positions"] = wrap_positions(
                    row["positions"], row["lattice"]).tolist()
                got[str(row["matpes_id"])] = row
        if len(got) == len(wanted_ids):
            break
    return got


def mic_backfill(split, raw_dir, sel, rows, reserve, min_dist, counter):
    """Replace selected rows failing ASE proper MIC with reserve rows
    (stratified order), fetching replacements in chunks. Fatal if the
    reserve is exhausted."""
    sel = list(sel)
    used = {c["matpes_id"] for c in sel}
    reserve = deque(reserve)
    while True:
        bad = [i for i, c in enumerate(sel)
               if ase_min_distance(rows[c["matpes_id"]]["species"],
                                   rows[c["matpes_id"]]["positions"],
                                   rows[c["matpes_id"]]["lattice"]) < min_dist]
        if not bad:
            return sel, rows
        counter["ase_mic_violators"] += len(bad)
        need = []
        while reserve and len(need) < len(bad):
            cand = reserve.popleft()
            if cand["matpes_id"] not in used:
                need.append(cand)
        if len(need) < len(bad):
            raise SystemExit("ERROR: ASE MIC reserve exhausted during backfill")
        new_rows = fetch_rows(split, raw_dir, {c["matpes_id"] for c in need})
        good = [c for c in need
                if ase_min_distance(new_rows[c["matpes_id"]]["species"],
                                    new_rows[c["matpes_id"]]["positions"],
                                    new_rows[c["matpes_id"]]["lattice"])
                >= min_dist]
        if len(good) < len(bad):
            # failing replacements stay out; loop draws more reserve
            rows.update({c["matpes_id"]: new_rows[c["matpes_id"]] for c in good})
            for slot, cand in zip(bad, good):
                used.discard(sel[slot]["matpes_id"])
                sel[slot] = cand
                used.add(cand["matpes_id"])
            counter["mic_backfill_fetch_rounds"] += 1
            continue
        rows.update({c["matpes_id"]: new_rows[c["matpes_id"]] for c in good})
        for slot, cand in zip(bad, good):
            used.discard(sel[slot]["matpes_id"])
            sel[slot] = cand
            used.add(cand["matpes_id"])
        counter["mic_backfilled"] += len(bad)


def write_split(name, ordered_metas, rows_by_id, outdir, split_label):
    path = os.path.join(outdir, f"{name}.xyz")
    with open(path, "w") as fh:
        for c in ordered_metas:
            fh.write(row_to_extxyz(rows_by_id[c["matpes_id"]], split_label))
    return path


def select(args):
    counter = Counter()
    ex_ids, ex_hashes = exclusion_sets(args.exclude_xyz)
    counter["excluded_prior_ids"] = len(ex_ids)
    seen_ids, seen_hashes, seen_mpids = set(ex_ids), set(ex_hashes), set()
    # --- validation first (native validation split only) ---
    valid_cands = collect_candidates("validation", args.raw_dir, args,
                                     seen_ids, seen_hashes, seen_mpids, counter)
    if len(valid_cands) < args.n_valid:
        raise SystemExit(f"ERROR: only {len(valid_cands)} eligible validation rows")
    valid_order = stratified_order(valid_cands, rare_zs=set())
    valid_sel = valid_order[:args.n_valid]
    valid_reserve = valid_order[args.n_valid:]
    valid_rows = fetch_rows("validation", args.raw_dir,
                            {c["matpes_id"] for c in valid_sel})
    valid_sel, valid_rows = mic_backfill("validation", args.raw_dir,
                                         valid_sel, valid_rows, valid_reserve,
                                         args.min_dist, counter)
    for c in valid_sel:  # claim selected validation rows before train pass
        seen_ids.add(c["matpes_id"])
        seen_hashes.add(c["geom_sha256"])
        if c["mp_id"] is not None:
            seen_mpids.add(c["mp_id"])
    valid_zs = set().union(*(c["zset"] for c in valid_sel))
    # --- train (native train split only) ---
    train_cands = collect_candidates("train", args.raw_dir, args,
                                     seen_ids, seen_hashes, seen_mpids, counter)
    if len(train_cands) < args.n_train:
        raise SystemExit(f"ERROR: only {len(train_cands)} eligible train rows")
    zfreq = Counter()
    for c in train_cands:
        zfreq.update(c["zset"])
    rare_zs = {z for z, k in zfreq.items()
               if k <= max(64, len(train_cands) // 200)}
    train_order = stratified_order(train_cands, rare_zs)
    train_sel = train_order[:args.n_train]
    train_reserve = train_order[args.n_train:]
    train_sel = ensure_z_coverage(train_sel, train_reserve, valid_zs, counter)
    train_rows = fetch_rows("train", args.raw_dir,
                            {c["matpes_id"] for c in train_sel})
    train_sel, train_rows = mic_backfill("train", args.raw_dir, train_sel,
                                         train_rows, train_reserve,
                                         args.min_dist, counter)
    train_sel = ensure_prefix_coverage(train_sel, valid_zs,
                                       args.n_train_nested, zfreq)
    # final Z guarantees (fatal if backfill/repair broke them)
    if not valid_zs <= set().union(*(c["zset"] for c in train_sel)):
        raise SystemExit("ERROR: train4096 does not cover validation Z")
    if not valid_zs <= set().union(*(c["zset"]
                                     for c in train_sel[:args.n_train_nested])):
        raise SystemExit("ERROR: nested train does not cover validation Z")
    train_nested = train_sel[:args.n_train_nested]
    valid_nested = valid_sel[:args.n_valid_nested]
    os.makedirs(args.outdir, exist_ok=True)
    paths = {}
    for name, sel, rows, label in (
            (f"train{args.n_train}", train_sel, train_rows, "train"),
            (f"valid{args.n_valid}", valid_sel, valid_rows, "validation")):
        paths[name] = write_split(name, sel, rows, args.outdir, label)
    for name, sel in ((f"train{args.n_train_nested}", train_nested),
                      (f"valid{args.n_valid_nested}", valid_nested)):
        rows = train_rows if name.startswith("train") else valid_rows
        label = "train" if name.startswith("train") else "validation"
        paths[name] = write_split(name, sel, rows, args.outdir, label)
    def zset_of(sel):
        return set().union(*(c["zset"] for c in sel)) if sel else set()
    train_z, valid_z = zset_of(train_sel), zset_of(valid_sel)
    def pairs_of(sel):
        out = set()
        for c in sel:
            zs = sorted(c["zset"])
            out.update((zs[i], zs[j]) for i in range(len(zs))
                       for j in range(i + 1, len(zs)))
        return out
    train_pairs, valid_pairs = pairs_of(train_sel), pairs_of(valid_sel)
    sel_by_name = {f"train{args.n_train}": train_sel,
                   f"valid{args.n_valid}": valid_sel,
                   f"train{args.n_train_nested}": train_nested,
                   f"valid{args.n_valid_nested}": valid_nested}
    manifest = {
        "dataset": REPO, "config": "PBE", "pinned_sha": PINNED_SHA,
        "citation": "Kaplan et al., MatPES, arXiv:2503.04070",
        "selection_rule": "full stratified round-robin order over "
                          "(element-count class x size bucket), file order "
                          "within strata (rare-Z rows first in train "
                          "queues); primary split = quota prefix; nested "
                          "files are prefixes (train prefix Z-repaired "
                          "within the selection)",
        "filters": {"max_atoms": args.max_atoms, "min_dist_A": args.min_dist,
                    "z_range": list(Z_RANGE),
                    "min_vol_per_atom_A3": MIN_VOL_PER_ATOM,
                    "max_E_per_atom_eV": MAX_E_PER_ATOM,
                    "max_force_eV_A": MAX_FORCE,
                    "max_stress_eV_A3": MAX_STRESS,
                    "wrapped_positions": True,
                    "min_dist_screen": "nearest-image upper bound "
                                       "(conservative scan screen)",
                    "min_dist_final": "ASE proper MIC on every selected "
                                      "record (backfilled from reserve)"},
        "exclusions": dict(counter),
        "mp_parent_overlap_train_valid": sorted(
            {c["mp_id"] for c in train_sel if c["mp_id"] is not None} &
            {c["mp_id"] for c in valid_sel if c["mp_id"] is not None}),
        "pair_coverage_note": "validation element pairs absent from train "
                              "are allowed (OOD pairs reported, not filtered); "
                              f"{len(valid_pairs - train_pairs)} of "
                              f"{len(valid_pairs)} validation pairs are OOD",
        "files": {name: {"path": os.path.basename(p),
                         "n_frames": len(sel_by_name[name]),
                         "sha256": sha256_file(p)}
                  for name, p in paths.items()},
        "z_train": sorted(train_z), "z_valid": sorted(valid_z),
        "valid_z_subset_of_train": valid_z <= train_z,
        "valid_pairs_covered_fraction": (
            len(valid_pairs & train_pairs) / len(valid_pairs)
            if valid_pairs else 1.0),
        "overlap_train_valid_ids": sorted(
            {c["matpes_id"] for c in train_sel} &
            {c["matpes_id"] for c in valid_sel}),
        "overlap_train_valid_geoms": sorted(
            {c["geom_sha256"] for c in train_sel} &
            {c["geom_sha256"] for c in valid_sel}),
        "contains_O_Sr_Ti_train": any(
            c["chemsys"] == "O-Sr-Ti" for c in train_sel),
        "contains_O_Ti_train": any(
            c["chemsys"] == "O-Ti" for c in train_sel),
        "source_parquet_sha256": {
            s: sha256_file(os.path.join(args.raw_dir, f"{s}.parquet"))
            for s in ("train", "validation")},
        "nested_is_prefix": True,
    }
    with open(os.path.join(args.outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"train={len(train_sel)} valid={len(valid_sel)} "
          f"train_nested={len(train_nested)} valid_nested={len(valid_nested)}")
    print(f"Z train={len(train_z)} valid={len(valid_z)} "
          f"valid_subset={manifest['valid_z_subset_of_train']} "
          f"pair_coverage={manifest['valid_pairs_covered_fraction']:.3f} "
          f"ood_pairs={len(valid_pairs - train_pairs)}/{len(valid_pairs)}")
    print(f"exclusions={dict(counter)}")
    print(f"wrote train{args.n_train}/valid{args.n_valid}/"
          f"train{args.n_train_nested}/valid{args.n_valid_nested}.xyz "
          f"+ manifest.json in {args.outdir}")
    return 0


def _parse_xyz(path):
    frames, lines = [], open(path).read().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i]); comment = lines[i + 1]; i += 2
        kv = dict(re.findall(r"(\w+)=(\S+)", comment))
        lm = re.search(r'Lattice="([^"]+)"', comment)
        lattice = [float(v) for v in lm.group(1).split()] if lm else None
        species, pos = [], []
        for j in range(n):
            tok = lines[i + j].split()
            species.append(tok[0])
            pos.append([float(tok[1]), float(tok[2]), float(tok[3])])
            assert len(tok) == 7 and all(math.isfinite(float(v)) for v in tok[4:7])
        i += n
        frames.append({"id": kv.get("matpes_id"), "species": species,
                       "pos": pos, "lattice": lattice, "kv": kv})
    return frames


def verify(args):
    from ase.data import atomic_numbers as Z
    ok = True
    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok = ok and bool(cond)
    man = json.load(open(os.path.join(args.outdir, "manifest.json")))
    min_dist = man["filters"]["min_dist_A"]
    data = {}
    for name, info in man["files"].items():
        path = os.path.join(args.outdir, info["path"])
        check(sha256_file(path) == info["sha256"], f"{name} sha256 matches manifest")
        data[name] = _parse_xyz(path)
        check(len(data[name]) == info["n_frames"], f"{name} frames={len(data[name])}")
    by_n = {info["n_frames"]: name for name, info in man["files"].items()
            if name.startswith("train")}
    by_nv = {info["n_frames"]: name for name, info in man["files"].items()
             if name.startswith("valid")}
    if len(by_n) == 2 and len(by_nv) == 2:
        tr_full, tr_nest = (by_n[k] for k in sorted(by_n, reverse=True))
        va_full, va_nest = (by_nv[k] for k in sorted(by_nv, reverse=True))
        ids = lambda nm: {f["id"] for f in data[nm]}
        check(ids(tr_nest) <= ids(tr_full), "nested train ids subset of full train")
        check(ids(va_nest) <= ids(va_full), "nested valid ids subset of full valid")
        check(not (ids(tr_full) & ids(va_full)), "train/valid ids disjoint")
        gh = lambda nm: {geom_hash(f["species"], f["pos"], f["lattice"])
                         for f in data[nm]}
        check(not (gh(tr_full) & gh(va_full)), "train/valid geometries disjoint")
        zt = {Z[s] for f in data[tr_full] for s in f["species"]}
        zv = {Z[s] for f in data[va_full] for s in f["species"]}
        ztn = {Z[s] for f in data[tr_nest] for s in f["species"]}
        check(zv <= zt, f"valid Z ({len(zv)}) subset of train4096 Z ({len(zt)})")
        check(zv <= ztn, f"valid Z subset of nested train Z ({len(ztn)})")
        check(all(len(f["species"]) <= 32 for f in data[tr_full] + data[va_full]),
              "size cap respected")
        bad = 0
        for nm in (tr_full, va_full):
            for f in data[nm]:
                if ase_min_distance(f["species"], f["pos"],
                                    f["lattice"]) < min_dist:
                    bad += 1
        check(bad == 0, f"ASE MIC >= {min_dist} A on all full-split frames "
                        f"(violators={bad})")
    else:
        check(False, "expected exactly 2 train + 2 valid files in manifest")
    print("ALL_OK" if ok else "FAILURES_PRESENT")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("select", help="stratified MatPES scale selection")
    ps.add_argument("--raw-dir", required=True)
    ps.add_argument("--outdir", required=True)
    ps.add_argument("--exclude-xyz", nargs="*", default=[])
    ps.add_argument("--n-train", type=int, default=4096)
    ps.add_argument("--n-valid", type=int, default=512)
    ps.add_argument("--n-train-nested", type=int, default=512)
    ps.add_argument("--n-valid-nested", type=int, default=128)
    ps.add_argument("--max-atoms", type=int, default=32)
    ps.add_argument("--min-dist", type=float, default=0.70)
    ps.set_defaults(fn=select)
    pv = sub.add_parser("verify", help="manifest/hash/coverage verification")
    pv.add_argument("--outdir", required=True)
    pv.set_defaults(fn=verify)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
