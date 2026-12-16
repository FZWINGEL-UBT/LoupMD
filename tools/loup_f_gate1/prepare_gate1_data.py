#!/usr/bin/env python3
"""Portable Gate-1 data preparation: teacher screen subsamples, DFT label
conversion to ASE extxyz, and geometry-overlap verification.

Only sto-contacts requires NumPy, ASE and the native LoupMD engine. Other
commands use the standard library only. All paths come from the CLI;
point outputs at scratch/NFS.

Subcommands:
  screen   Deterministic evenly-spaced subsample of an existing train/valid
           pair (original splits preserved, test files never touched):
             indices = floor((i + 0.5) * N / k), k = --train-n / --valid-n.
           Asserts geometry-hash disjointness between the two selections.
  sto-qe   Convert QE-labelled STO frames (DFT_energy/DFT_forces/DFT_stress,
           or REF_* equivalents) to ASE energy/forces/stress, using the
           documented disjoint M0 sets from selection.json frame_ids:
           train = train_ft, valid = train_ev (test sets never included), and the
           optional Round-1 batch as valid_r1. Stress: _JSON 3x3 -> Voigt
           (xx, yy, zz, yz, xz, xy), ASE sign convention as labelled.
  sto-contacts
           Compress the nearest O-O pair on every fifth frozen QE train_ft
           frame. Label all 12 with the pinned MH-1 omat_pbe bundle, for
           --train-head teacher=FILE --head-weight teacher=0.0375.
  nb-dft   Convert LoupDFT-labelled NaNbOCl4 frames: keep only frames with
           the requested natoms and exact species set, dedupe by pool_id and
           geometry hash, optionally exclude geometries present in a teacher
           corpus (--exclude-teacher, repeatable), deterministic hash-order
           split (every 5th sorted-by-geometry-sha256 frame -> valid).
           Stress: flat symmetric 3x3 or 6-vector -> Voigt. The labeller's
           `energy`/`forces` columns are used as-is; separate D3 component
           columns (dft_d3_forces / d3_energy_eV) are NOT summed in — see the
           provenance note this writes (confirm inclusion before fitting
           absolute energies).
  hot-adjunct
           Deterministic teacher-only hot-frame adjunct from a melt corpus
           (fixed quantities melt48/melt_valid 48 + melt12 nested 12):
           whole-trajectory exclusion (--exclude files, by trajectory_id /
           md_seed+replica+seed, plus 4dp geometry hash, duplicates removed),
           first 3 trajectories per eligible temperature bin (>= --min-temp)
           reserved whole for validation, remaining trajectories for
           training; per bin, evenly-spaced frame positions round-robin
           across trajectories (no contiguous first-frame blocks, no
           trajectory split across train/validation); nested subset picks
           one selected frame from each of the first 3 training replicas
           per bin. Frames written verbatim (headers/labels preserved).
  verify   Print per-file counts, species, comment-key layout (energy key,
           stress layout, Lattice presence), file sha256 and per-frame
           geometry fingerprints (sha256[:16], species+positions @4dp);
           optionally report overlap against another file.

Geometry identity: sha256 over the species sequence and positions rounded
to 4 decimal places (6 dp also checked where stated). Exclusions are always
reported in the written provenance, never silent.
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

# ------------------------------------------------------------------ extxyz I/O

def parse_props(spec):
    cols, pos, parts = {}, 0, spec.split(":")
    for i in range(0, len(parts) - 2, 3):
        name, width = parts[i], int(parts[i + 2])
        cols[name] = (pos, width)
        pos += width
    return cols


def parse_kv(comment):
    kv = {}
    for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', comment):
        v = m.group(2)
        kv[m.group(1)] = v[1:-1] if v.startswith('"') else v
    return kv


def read_frames(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    frames, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].strip())
        comment = lines[i + 1]
        kv = parse_kv(comment)
        cols = parse_props(kv.get("Properties", "species:S:1:pos:R:3"))
        species, pos, extra = [], [], {}
        for al in lines[i + 2:i + 2 + n]:
            toks = al.split()
            species.append(toks[0])
            vals = [float(x) for x in toks[1:]]  # species column removed: shift by 1
            ps, pw = cols.get("pos", (1, 3))
            pos.append(vals[ps - 1:ps - 1 + pw])
            for name, (s, w) in cols.items():
                if name not in ("species", "pos"):
                    extra.setdefault(name, []).append(vals[s - 1:s - 1 + w])
        frames.append({"n": n, "comment": comment, "kv": kv, "species": species,
                       "pos": pos, "extra": extra,
                       "raw": "\n".join(lines[i:i + 2 + n]) + "\n"})
        i += 2 + n
    return frames


def geom_hash(fr, dp=4):
    h = hashlib.sha256()
    h.update(",".join(fr["species"]).encode())
    for p in fr["pos"]:
        h.update(",".join(f"{v:.{dp}f}" for v in p).encode())
    return h.hexdigest()


def hash_set(frames, dp=4):
    return {geom_hash(f, dp) for f in frames}


def voigt_from_3x3(m):
    return [m[0][0], m[1][1], m[2][2], m[1][2], m[0][2], m[0][1]]


def voigt_from_flat(vals):
    if len(vals) == 6:
        return list(vals)
    if len(vals) == 9:  # row-major symmetric 3x3
        return [vals[0], vals[4], vals[8], vals[5], vals[2], vals[1]]
    raise ValueError(f"stress with {len(vals)} components")


def get_energy(fr):
    for k in ("DFT_energy", "REF_energy", "energy"):
        if k in fr["kv"]:
            return float(fr["kv"][k])
    raise KeyError(f"no energy key among {sorted(fr['kv'])}")


def get_forces(fr):
    for name in ("DFT_forces", "REF_forces", "forces"):
        if name in fr["extra"]:
            return fr["extra"][name]
    raise KeyError(f"no forces column among {sorted(fr['extra'])}")


def get_stress_voigt(fr):
    for k in ("DFT_stress", "REF_stress", "stress"):
        if k in fr["kv"]:
            v = fr["kv"][k]
            if v.startswith("_JSON"):
                return voigt_from_3x3(json.loads(v[5:].strip()))
            return voigt_from_flat([float(x) for x in v.split()])
    return None


def write_ase(frames, path, extra_comment):
    with open(path, "w") as fh:
        for fr in frames:
            energy, forces, stress = get_energy(fr), get_forces(fr), get_stress_voigt(fr)
            lattice = fr["kv"].get("Lattice", "")
            lat = f'Lattice="{lattice}" ' if lattice else ""
            stress_s = 'stress="' + " ".join(f"{v:.10g}" for v in stress) + '" ' if stress else ""
            keep = {k: fr["kv"][k] for k in ("frame_id", "trajectory_id", "pool_id",
                                             "route_class", "dft_protocol")
                    if k in fr["kv"]}
            keep_s = " ".join(f'{k}="{v}"' if " " in v else f"{k}={v}" for k, v in keep.items())
            fh.write(f"{fr['n']}\n")
            fh.write(f"{lat}Properties=species:S:1:pos:R:3:forces:R:3 energy={energy!r} "
                     f"{stress_s}{extra_comment} {keep_s} "
                     f"pbc=\"{'T T T' if lattice else 'F F F'}\"\n")
            for sp, p, f in zip(fr["species"], fr["pos"], forces):
                fh.write(f"{sp} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {f[0]:.8f} {f[1]:.8f} {f[2]:.8f}\n")


def evenly(n, k):
    return [int((i + 0.5) * n / k) for i in range(k)]


# ------------------------------------------------------------------ subcommands

def cmd_screen(a):
    tr, va = read_frames(a.train), read_frames(a.valid)
    ti, vi = evenly(len(tr), a.train_n), evenly(len(va), a.valid_n)
    sel_tr, sel_va = [tr[i] for i in ti], [va[i] for i in vi]
    for dp in (4, 6):
        assert not (hash_set(sel_tr, dp) & hash_set(sel_va, dp)), f"train/valid overlap @{dp}dp"
    os.makedirs(a.outdir, exist_ok=True)
    for frames, fname in ((sel_tr, "train16.xyz"), (sel_va, "valid6.xyz")):
        with open(os.path.join(a.outdir, fname), "w") as fh:
            for f in frames:
                fh.write(f["raw"])
    manifest = {"train_source": a.train, "train_frames_total": len(tr), "train_indices": ti,
                "valid_source": a.valid, "valid_frames_total": len(va), "valid_indices": vi,
                "rule": "floor((i+0.5)*N/k); original splits preserved; test never read; frames verbatim",
                "train_geom_sha256_4dp": sorted(hash_set(sel_tr)),
                "valid_geom_sha256_4dp": sorted(hash_set(sel_va))}
    with open(os.path.join(a.outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"screen: train {len(tr)}->{len(sel_tr)} valid {len(va)}->{len(sel_va)} disjoint OK -> {a.outdir}")


def cmd_sto_qe(a):
    dft_all = read_frames(a.dft_qe)
    by_id = {f["kv"].get("frame_id"): f for f in dft_all}
    sel = json.load(open(a.selection))["sets"]
    sets = {name: [by_id[fid] for fid in s["frame_ids"]] for name, s in sel.items()}
    train = sets[a.train_set]
    valid = [f for name in a.valid_sets.split(",") for f in sets[name]]
    h_tr = hash_set(train)
    valid_clean = [f for f in valid if geom_hash(f) not in h_tr]
    dropped = len(valid) - len(valid_clean)
    os.makedirs(a.outdir, exist_ok=True)
    write_ase(train, os.path.join(a.outdir, "train.xyz"), "label=DFT_QE_PBE source=dft_qe")
    write_ase(valid_clean, os.path.join(a.outdir, "valid.xyz"), "label=DFT_QE_PBE source=dft_qe")
    r1_clean = []
    if a.r1_batch:
        h_all = h_tr | hash_set(valid_clean)
        r1 = read_frames(a.r1_batch)
        r1_clean = [f for f in r1 if geom_hash(f) not in h_all]
        write_ase(r1_clean, os.path.join(a.outdir, "valid_r1.xyz"), "label=DFT_QE_PBE source=r1_batch")
    prov = (f"STO QE DFT conversion\nsource_dft={a.dft_qe}\nselection={a.selection}\n"
            f"train_set={a.train_set} ({len(train)} fr)\nvalid_sets={a.valid_sets} "
            f"({len(valid_clean)} fr, {dropped} geometry collisions dropped)\n"
            f"r1_batch={a.r1_batch or '-'} ({len(r1_clean)} fr kept)\n"
            "labels: DFT_energy/DFT_forces/DFT_stress (or REF_*) -> ASE energy/forces/stress(Voigt xx yy zz yz xz xy)\n")
    open(os.path.join(a.outdir, "provenance.txt"), "w").write(prov)
    print(f"sto-qe: train={len(train)} valid={len(valid_clean)} (dropped {dropped}) r1={len(r1_clean)} -> {a.outdir}")


def cmd_nb_dft(a):
    want_species = set(a.species.split(","))
    raw, skipped = [], []
    for p in a.input:
        frames = read_frames(p)
        keep = [f for f in frames if f["n"] == a.natoms and set(f["species"]) == want_species]
        if len(keep) != len(frames):
            skipped.append(f"{p}: kept {len(keep)}/{len(frames)}")
        raw += keep
    seen_pool, dedup = set(), []
    for f in raw:
        pid = f["kv"].get("pool_id")
        if pid and pid in seen_pool:
            continue
        seen_pool.add(pid)
        dedup.append(f)
    seen_h, uniq = set(), []
    for f in dedup:
        h = geom_hash(f)
        if h not in seen_h:
            seen_h.add(h)
            uniq.append(f)
    excluded = 0
    if a.exclude_teacher:
        h_teacher = set()
        for p in a.exclude_teacher:
            h_teacher |= hash_set(read_frames(p))
        clean = [f for f in uniq if geom_hash(f) not in h_teacher]
        excluded = len(uniq) - len(clean)
        uniq = clean
    order = sorted(range(len(uniq)), key=lambda i: geom_hash(uniq[i]))
    valid_idx = {order[i] for i in range(len(order)) if i % a.valid_every == a.valid_every - 1}
    train = [f for i, f in enumerate(uniq) if i not in valid_idx]
    valid = [f for i, f in enumerate(uniq) if i in valid_idx]
    assert not (hash_set(train) & hash_set(valid))
    os.makedirs(a.outdir, exist_ok=True)
    note = "label=DFT_converted note=energy/forces-as-labelled_D3-not-summed"
    write_ase(train, os.path.join(a.outdir, "train.xyz"), note)
    write_ase(valid, os.path.join(a.outdir, "valid.xyz"), note)
    prov = (f"NaNbOCl4 DFT conversion (generic)\ninputs={a.input}\nskipped={skipped}\n"
            f"raw_kept={len(raw)} unique={len(dedup)} after_geom_dedupe+teacher_exclusion={len(uniq)} "
            f"(teacher_excluded={excluded})\nsplit: hash-order every {a.valid_every}th -> valid; "
            f"train={len(train)} valid={len(valid)}\n"
            "WARNING: labeller writes separate D3 components (d3_energy_eV / dft_d3_forces); "
            "this script does NOT add them. Confirm whether D3 is already inside the "
            "energy/forces columns before fitting absolute energies.\n"
            "WARNING: geometry exclusion vs a teacher corpus does NOT certify independence "
            "from teacher fine-tuning on the same labelled pools — check pool provenance.\n")
    open(os.path.join(a.outdir, "provenance.txt"), "w").write(prov)
    print(f"nb-dft: raw={len(raw)} unique={len(uniq)} teacher_excluded={excluded} train={len(train)} valid={len(valid)}")


def _traj_key(fr):
    kv = fr["kv"]
    if kv.get("trajectory_id"):
        return f"trajectory_id={kv['trajectory_id']}"
    return "md_seed={}|replica={}|seed={}".format(
        kv.get("md_seed"), kv.get("replica"), kv.get("seed"))


def _temp_K(fr):
    v = fr["kv"].get("temperature_K")
    return float(v) if v is not None else None


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sto_contact(frame, radius):
    """Compress about the minimum-image midpoint, retaining each site's image."""
    import numpy as np
    from ase.geometry import find_mic

    cell = np.fromstring(frame["kv"]["Lattice"], sep=" ").reshape(3, 3)
    pos = np.array(frame["pos"])
    oxygen = np.flatnonzero(np.array(frame["species"]) == "O")
    left, right = np.triu_indices(len(oxygen), k=1)
    left, right = oxygen[left], oxygen[right]
    delta = pos[right] - pos[left]
    vectors, lengths = find_mic(delta, cell, pbc=True)
    k = lengths.argmin()
    i, j = left[k], right[k]
    unit = vectors[k] / lengths[k]
    shift = np.rint((vectors[k] - delta[k]) @ np.linalg.inv(cell)).astype(int)
    image = shift @ cell
    midpoint = (pos[i] + pos[j] + image) * 0.5
    pos[i] = midpoint - 0.5 * radius * unit
    pos[j] = midpoint + 0.5 * radius * unit - image
    return cell, pos, i, j, unit


def cmd_sto_contacts(a):
    # Pin the entire train_ft split (including order) and the head-specific
    # MH-1 omat_pbe export for O, Ti, Sr. Never export or resolve a model label.
    train_sha = "6196a97716a68b33c737f7f533a5604b7d90f6c855a6960ac55e7d2834058193"
    bundle_sha = "216042fbe387adab8580e36ddff6f6ed89b3ac2c7d517a3428217597f5b69522"
    if os.path.lexists(a.output):
        raise SystemExit(f"sto-contacts: refusing to overwrite {a.output}")
    if _file_sha256(a.train) != train_sha:
        raise SystemExit(f"sto-contacts: expected 60-frame QE train_ft SHA-256 {train_sha}")
    if _file_sha256(a.bundle) != bundle_sha:
        raise SystemExit(f"sto-contacts: expected MH-1 omat_pbe bundle SHA-256 {bundle_sha}")

    import numpy as np
    from ase.data import atomic_numbers
    import loupmd

    def fmt(values):
        return " ".join(f"{v:.17g}" for v in values)

    engine = loupmd.LoupEngine(a.bundle)
    # The trainer multiplies this once by the shared teacher head weight.
    weight = 0.001 / 0.0375
    lines, outward = [], []
    for index, frame in enumerate(read_frames(a.train)):
        if index % 5:
            continue
        radius = (1.05, 1.30, 1.55)[(index // 5) % 3]
        cell, pos, i, j, unit = _sto_contact(frame, radius)
        species = frame["species"]
        engine.set_system([atomic_numbers[s] for s in species], skin=0.5)
        energy, forces, stress = engine.evaluate(pos, cell, compute_stress=True)
        if not (np.isfinite(energy) and np.isfinite(forces).all() and np.isfinite(stress).all()):
            raise SystemExit(f"sto-contacts: nonfinite teacher labels at train frame {index}")
        outward.append(0.5 * (forces[j] - forces[i]) @ unit)
        if outward[-1] <= 0:
            raise SystemExit(f"sto-contacts: non-repulsive O-O pair at train frame {index}")

        # New headers and atom rows: no QE labels, no core subtraction or offsets.
        lines.append(str(len(species)))
        lines.append(
            f'Lattice="{fmt(cell.ravel())}" Properties=species:S:1:pos:R:3:forces:R:3 '
            f'energy={energy:.17g} stress="{fmt(voigt_from_3x3(stress))}" '
            f'source=mh1-omat teacher_head=omat_pbe teacher_bundle_sha256={bundle_sha} '
            f'split=train parent_frame={index} parent_id={frame["kv"]["frame_id"]} '
            f'OO_i={i} OO_j={j} target_A={radius} pbc="T T T" weight={weight:.17g}')
        lines.extend(f"{s} {fmt(p)} {fmt(f)}" for s, p, f in zip(species, pos, forces))

    with open(a.output, "x", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"sto-contacts: {len(outward)} frames, min outward force {min(outward):.9g} eV/A, "
          f"sha256={_file_sha256(a.output)} -> {a.output}")


def _bin_quotas(total, nbins):
    base, rem = divmod(total, nbins)
    return [base + (1 if i < rem else 0) for i in range(nbins)]


def cmd_hot_adjunct(a):
    """Fixed-quantity hot adjunct: melt48 (train) / melt_valid / melt12.

    Eligibility: temperature_K present and >= --min-temp, trajectory absent
    from every --exclude file, 4dp geometry hash absent from every --exclude
    file and not duplicated earlier in the source. Per temperature bin the
    first 3 trajectory keys (sorted) are reserved whole for validation; the
    remaining trajectories supply training. Within a bin, each trajectory
    contributes evenly spaced candidate positions (screen rule), drawn
    round-robin across trajectories — picks span whole trajectories and
    replicas, never contiguous first-frame blocks. Both quotas must be met
    exactly or the command fails. Nested melt12: per bin, one melt48 frame
    from each of the first 3 training trajectories (closest to that
    trajectory's median source index). Frames verbatim.
    """
    n_train = n_valid = 48
    nested_per_bin = 3
    src = read_frames(a.source)
    excl_trajs, excl_hashes, excl_info = set(), set(), []
    for p in a.exclude or []:
        ef = read_frames(p)
        excl_trajs |= {_traj_key(f) for f in ef}
        excl_hashes |= hash_set(ef)
        excl_info.append({"path": p, "frames": len(ef),
                          "sha256": _file_sha256(p)})
    bins, seen_hashes = {}, set()
    for idx, fr in enumerate(src):
        t = _temp_K(fr)
        if t is None or t < a.min_temp:
            continue
        tk, gh = _traj_key(fr), geom_hash(fr)
        if tk in excl_trajs or gh in excl_hashes or gh in seen_hashes:
            continue
        seen_hashes.add(gh)
        bins.setdefault(t, {}).setdefault(tk, []).append(idx)
    if not bins:
        raise SystemExit("hot-adjunct: no eligible hot frames after exclusions")
    bin_keys = sorted(bins)
    quotas_train = _bin_quotas(n_train, len(bin_keys))
    quotas_valid = _bin_quotas(n_valid, len(bin_keys))
    reserved = {b: sorted(bins[b])[:3] for b in bin_keys}
    train_trajs = {b: [tk for tk in sorted(bins[b]) if tk not in reserved[b]]
                   for b in bin_keys}

    def bin_picks(bin_to_trajs, quotas):
        picked_all = []
        for bi, b in enumerate(bin_keys):
            cand = {}
            for tk in bin_to_trajs[b]:
                idxs = sorted(bins[b][tk])
                cand[tk] = list(dict.fromkeys(
                    idxs[i] for i in evenly(len(idxs), quotas[bi])))
            picked, ptr = [], {tk: 0 for tk in cand}
            while len(picked) < quotas[bi]:
                progressed = False
                for tk in sorted(cand):
                    if len(picked) >= quotas[bi]:
                        break
                    if ptr[tk] < len(cand[tk]):
                        picked.append((tk, cand[tk][ptr[tk]]))
                        ptr[tk] += 1
                        progressed = True
                if not progressed:
                    break
            picked_all.extend(picked)
        return picked_all

    train_sel = bin_picks(train_trajs, quotas_train)
    valid_sel = bin_picks(reserved, quotas_valid)
    if len(train_sel) != n_train:
        raise SystemExit(f"hot-adjunct: train quota unmet {len(train_sel)}/{n_train}")
    if len(valid_sel) != n_valid:
        raise SystemExit(f"hot-adjunct: valid quota unmet {len(valid_sel)}/{n_valid}")
    train_by_traj = {}
    for tk, i in train_sel:
        train_by_traj.setdefault(tk, []).append(i)
    nested_sel = []
    for b in bin_keys:
        for tk in train_trajs[b][:nested_per_bin]:
            all_idx = sorted(bins[b][tk])
            med = all_idx[len(all_idx) // 2]
            nested_sel.append((tk, min(train_by_traj[tk],
                                       key=lambda i: (abs(i - med), i))))
    tr_trajs = {tk for tk, _ in train_sel}
    va_trajs = {tk for tk, _ in valid_sel}
    if tr_trajs & va_trajs:
        raise SystemExit(f"hot-adjunct: trajectory split train/valid {sorted(tr_trajs & va_trajs)}")
    if (tr_trajs | va_trajs) & excl_trajs:
        raise SystemExit("hot-adjunct: excluded trajectory selected")
    if hash_set([src[i] for _, i in train_sel]) & hash_set([src[i] for _, i in valid_sel]):
        raise SystemExit("hot-adjunct: geometry hash overlap train/valid")
    if not {i for _, i in nested_sel} <= {i for _, i in train_sel}:
        raise SystemExit("hot-adjunct: nested subset not within melt48")
    os.makedirs(a.outdir, exist_ok=True)
    for sel, fname in ((train_sel, "melt48.xyz"), (valid_sel, "melt_valid.xyz"),
                       (nested_sel, "melt12.xyz")):
        with open(os.path.join(a.outdir, fname), "w") as fh:
            for _, i in sel:
                fh.write(src[i]["raw"])
    def temp_hist(sel):
        return {str(k): v for k, v in sorted(
            Counter(_temp_K(src[i]) for _, i in sel).items())}
    def sel_info(sel, fname):
        return {"frames": len(sel),
                "trajectories": len({tk for tk, _ in sel}),
                "temperature_K": temp_hist(sel),
                "sha256": _file_sha256(os.path.join(a.outdir, fname))}
    prov = {
        "source": a.source, "source_sha256": _file_sha256(a.source),
        "source_frames": len(src), "min_temp_K": a.min_temp,
        "excluded_files": excl_info,
        "rule": "fixed melt48/melt_valid 48 + nested melt12 12; "
                "eligible temperature_K>=min_temp, trajectory_id (fallback "
                "md_seed|replica|seed) and 4dp geometry hash absent from all "
                "--exclude files, duplicate geometries dropped (first kept); "
                "first 3 trajectories/bin reserved whole for validation, "
                "rest train; per-bin evenly-spaced positions round-robin "
                "across trajectories; nested = 1 melt48 frame from each of "
                "first 3 train replicas/bin (closest to replica median); "
                "no trajectory split; quotas fatal if unmet; frames verbatim",
        "bins_K": {str(b): {"trajectories_total": len(bins[b]),
                            "reserved_trajectories": reserved[b],
                            "train_trajectories": train_trajs[b]}
                   for b in bin_keys},
        "selected": {"melt48": sel_info(train_sel, "melt48.xyz"),
                     "melt_valid": sel_info(valid_sel, "melt_valid.xyz"),
                     "melt12": sel_info(nested_sel, "melt12.xyz")},
        "labels": "preserved verbatim from source (REF_energy eV, REF_forces "
                  "eV/Angstrom, REF_stress _JSON 3x3 eV/Angstrom^3 ASE sign, "
                  "teacher labels as stored; no synthetic labels)",
    }
    with open(os.path.join(a.outdir, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    print(f"hot-adjunct: train={len(train_sel)} valid={len(valid_sel)} "
          f"nested={len(nested_sel)} bins={bin_keys} -> {a.outdir}")


def cmd_verify(a):
    frames = read_frames(a.file)
    file_sha = hashlib.sha256(open(a.file, "rb").read()).hexdigest()
    props = Counter(f["kv"].get("Properties") for f in frames)
    layouts = Counter()
    for f in frames:
        s = get_stress_voigt(f)
        layouts["ABSENT" if s is None else f"voigt{len(s)}"] += 1
    ekeys = Counter(next((k for k in ("energy", "REF_energy", "DFT_energy") if k in f["kv"]), "NONE")
                    for f in frames)
    hashes = [geom_hash(f)[:16] for f in frames]
    out = {"file": a.file, "file_sha256": file_sha, "frames": len(frames),
           "natoms": {str(k): v for k, v in Counter(f["n"] for f in frames).items()},
           "species_frame0": dict(Counter(frames[0]["species"])) if frames else {},
           "properties": {str(k): v for k, v in props.items()},
           "energy_keys": dict(ekeys), "stress_layout": dict(layouts),
           "lattice_frames": sum(1 for f in frames if "Lattice" in f["kv"]),
           "geom_sha256_16": hashes}
    if a.against:
        other = read_frames(a.against)
        out["overlap_against"] = a.against
        out["overlap_geom_4dp"] = len(hash_set(frames) & hash_set(other))
        out["overlap_geom_6dp"] = len(hash_set(frames, 6) & hash_set(other, 6))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("screen")
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--train-n", type=int, default=16)
    p.add_argument("--valid-n", type=int, default=6)
    p.set_defaults(fn=cmd_screen)

    p = sub.add_parser("sto-qe")
    p.add_argument("--dft-qe", required=True)
    p.add_argument("--selection", required=True)
    p.add_argument("--r1-batch", default="")
    p.add_argument("--train-set", default="train_ft")
    p.add_argument("--valid-sets", default="train_ev",
                   help="comma list; default train_ev only — test sets stay untouched unless explicitly requested")
    p.add_argument("--outdir", required=True)
    p.set_defaults(fn=cmd_sto_qe)

    p = sub.add_parser("sto-contacts", help="native MH-1 omat_pbe O-O contact replay for STO")
    p.add_argument("--train", required=True, help="frozen 60-frame QE train_ft train.xyz")
    p.add_argument("--bundle", required=True, help="pinned MH-1 omat_pbe O/Ti/Sr .loup")
    p.add_argument("--output", required=True, help="new XYZ for --train-head teacher=FILE "
                   "--head-weight teacher=0.0375")
    p.set_defaults(fn=cmd_sto_contacts)

    p = sub.add_parser("nb-dft")
    p.add_argument("--input", action="append", required=True, help="labelled extxyz (repeatable)")
    p.add_argument("--exclude-teacher", action="append", default=[],
                   help="teacher corpus extxyz to exclude geometries from (repeatable)")
    p.add_argument("--natoms", type=int, default=28)
    p.add_argument("--species", default="Na,Nb,O,Cl")
    p.add_argument("--valid-every", type=int, default=5)
    p.add_argument("--outdir", required=True)
    p.set_defaults(fn=cmd_nb_dft)

    p = sub.add_parser("hot-adjunct")
    p.add_argument("--source", required=True, help="melt corpus extxyz (read-only)")
    p.add_argument("--exclude", action="append", default=[],
                   help="earlier extxyz whose trajectories/geometries are excluded (repeatable)")
    p.add_argument("--outdir", required=True)
    p.add_argument("--min-temp", type=float, default=1800.0)
    p.set_defaults(fn=cmd_hot_adjunct)

    p = sub.add_parser("verify")
    p.add_argument("--file", required=True)
    p.add_argument("--against", default="")
    p.set_defaults(fn=cmd_verify)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
