"""Read training raw data only. Reconstruct prefixes and screen new examples.
Kaplan et al., MatPES arXiv:2503.04070, PBE v2025.3 (BSD-3-Clause).
Barroso-Luque et al., OMat24 arXiv:2410.12771 (CC BY 4.0), 241018 TRAIN.
"""

import json
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import lmdb
import numpy as np
import pyarrow.parquet as pq
from ase.geometry import minkowski_reduce
from boundary import Z, evals, formula, frames, heads, identity, sym
from census import mat, prefix, raw, read, sha, sources
from geometry import decode, geometry

COLS = "matpes_id functional mp_id formula_pretty chemsys nsites lattice pbc species positions forces energy stress provenance".split()

PIN = "d989f232ca2cf792b2aecdfa5d0086a81bc71f20"


def numbers(v):
    return " ".join(repr(float(x)) for x in v)


def serialize(m, r, z, c, p, uid, peak):
    start = f'{len(z)}\nLattice="{numbers(c.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 energy={r["energy"]!r} '
    if m:
        stress = " ".join(f"{v * (-0.1 / 160.2176634):.10g}" for v in r["stress"])
        head = f'stress="{stress}" matpes_id={uid} mp_id={r["mp_id"]} formula_pretty="{r["formula_pretty"]}" chemsys={r["chemsys"]} functional=PBE split=train source=materialyze/matpes@{PIN} pbc="T T T"'
        lines = "".join(
            f"{sym[a]} {x:.8f} {y:.8f} {w:.8f} {u:.8f} {v:.8f} {t:.8f}\n"
            for a, (x, y, w), (u, v, t) in zip(z, p.tolist(), r["forces"], strict=True)
        )
    else:
        stress = numbers(r["stress"][i] for i in [0, 5, 4, 5, 1, 3, 4, 3, 2])
        head = f'stress="{stress}" pbc="T T T" source=dft sid={uid}'
        lines = "".join(
            f"{sym[a]} {numbers(x)} {numbers(v)}\n"
            for a, x, v in zip(z, p.tolist(), r["forces"], strict=True)
        )
    if not m:
        head += f" weight={min(1.0, (35 / peak) ** 1.5) if peak else 1.0:.9g}"
    return (start + head + "\n" + lines).encode()


def record(m, r, shard, key, index):
    if m:
        uid = r["matpes_id"]
        pid = r["mp_id"]
        z = bytes(Z[s] for s in r["species"])
        n = r["nsites"]
        assert r["functional"] == "PBE" and len(z) == n
        index = slots.get(uid, -1)
        family = r["provenance"]["md_ensemble"] or "static"
        temp = r["provenance"]["md_temperature"]
        cell = r["lattice"]
    else:
        d = r["data"]
        uid = d["sid"]
        pid = d["parent_id"].split("_")[0]
        z = bytes(r["numbers"])
        n = len(z)
        family = d["parent_prototype_label"]
        temp = sources[shard]["sampling_K"]
        cell = r["cell"]
        assert (
            d["task_type"] == "Static"
            and d["calc_id"] == sources[shard]["calc_id"]
            and uid.startswith(d["parent_id"] + "_")
        )
    if not 2 <= n <= 64 or not vocab.issuperset(z):
        return "size_vocab"
    if not uid or not pid or uid in banned_ids or pid in banned_parents:
        return "identity"
    form = formula(bytes(sorted(z)))
    if form in blocked:
        return "formula"
    c = np.array(cell, float).reshape(3, 3)
    p = np.array(r["positions"], float)
    f = np.array(r["forces"], float)
    s = np.array(r["stress"], float)
    e = r["energy"]
    if r["pbc"] != [True] * 3 or not all(np.isfinite(a).all() for a in (c, p, f, s, e)):
        return "nonfinite_pbc"
    assert f.shape == p.shape == (n, 3) and s.shape == (6,)
    peak = max(x * x + y * y + w * w for x, y, w in r["forces"]) ** 0.5
    if m:
        if abs(e) / n > 50 or peak > 150:
            return "labels"
        if uid not in donors and np.abs(s).max() * 0.1 / 160.2176634 > 1:
            return "stress"
        if index < 0 and np.abs(f).max() > 25:
            return "force_tail"
    elif not -30 <= e / n <= 5 or np.abs(s).max() > 2 or peak > 150:
        return "labels"
    if abs(np.linalg.det(c)) < n * (2 if m else 3):
        return "volume"
    hashes, dist, heavy, vpa, recip, wrapped = geometry(z, c, p)
    if not m and (vpa > 120 or recip > 1):
        return "cell"
    if m and recip > 1:
        # Original MatPES selection used MIC, not a basis-dependent height cut.
        # For skew original cells also test the shortest nonzero lattice vector.
        if index < 0 or min(np.linalg.norm(minkowski_reduce(c)[0], axis=1)) < 0.70:
            return "cell"
    if dist < (0.70 if m else 0.75):
        return "min_distance"
    prior = 0 <= index < len(original)
    if not prior:
        text = serialize(m, r, z, c, wrapped, uid, peak)
        if m:
            printed = np.array([a.split()[1:4] for a in text.splitlines()[2:]], float)
            assert np.max(np.abs(wrapped - printed)) <= 5.001e-9
        else:
            printed = wrapped
    else:
        # Different BLAS builds can place boundary atoms in a neighboring image.
        # Check labels at source precision and geometry modulo lattice translations.
        text = original[index]
        size, h, *lines = text.splitlines()
        zz, cc, printed, ff, ee, ss = decode((size, h, lines))
        assert identity(h) == (uid, pid) and z == zz and np.array_equal(c, cc) and e == ee
        if m:
            assert np.max(np.abs(f - ff)) <= 5.001e-9
            assert np.array_equal(ss, [float(f"{v * (-0.1 / 160.2176634):.10g}") for v in s])
        else:
            assert np.array_equal(ff, f) and np.array_equal(ss, s[[0, 5, 4, 5, 1, 3, 4, 3, 2]])
        delta = (printed - p) @ np.linalg.inv(c)
        assert np.max(np.abs((delta - np.rint(delta)) @ c)) <= (5.001e-9 if m else 1e-10), uid
    ph, dist2, *_ = geometry(z, c, printed)
    if dist2 < (0.70 if m else 0.75):
        return "rounding"
    hashes = tuple(dict.fromkeys(hashes + ph))
    return (
        index,
        shard,
        key,
        uid,
        pid,
        form,
        family,
        temp,
        n,
        peak,
        dist,
        vpa,
        recip,
        hashes,
        text,
    )


def process(source):
    counts = Counter()
    out = []

    def add(row):
        if isinstance(row, str):
            counts[row] += 1
        else:
            out.append(row)

    if isinstance(source, int):
        table = pq.ParquetFile(mat).read_row_group(source, columns=COLS, use_threads=False)
        for i, r in enumerate(table.to_pylist(), start=starts[source]):
            add(record(True, r, "train.parquet", i, -1))
    else:
        path = raw / source
        assert sha(path) == sources[source]["sha256"]
        with (
            lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env,
            env.begin() as txn,
        ):
            for k, idx in selected[source]:
                add(record(False, read(txn.get(str(k).encode())), source, k, idx))
    with open(f"tmp/{source}.bin", "wb") as f:
        pickle.dump(out, f, protocol=5)
    counts["eligible"] = len(out)
    return counts


def holdout(path):
    return [geometry(*decode(frame)[:3])[0] for frame in frames(path)]


if __name__ == "__main__":
    with open("tmp/boundary.pkl", "rb") as f:
        base, hold, (banned_ids, banned_parents, blocked), vocab = pickle.load(f)
    donors = set()
    selected = defaultdict(list)
    for head in sys.argv[1:] or ["eval", *heads]:
        if head == "eval":
            paths = [path for pair in evals.values() for path in pair]
            with get_context("fork").Pool(12) as pool:
                groups = dict(zip(map(str, paths), pool.map(holdout, paths)))
            with open("tmp/eval.pkl", "wb") as f:
                pickle.dump(groups, f, protocol=5)
            print("evaluation geometry keys", sum(map(len, groups.values())))
            continue
        idx = heads.index(head)
        original = [n + h + b"".join(a) for n, h, a in frames(prefix[idx])]
        slots = {r[0]: i for i, r in enumerate(base[idx])}
        assert len(slots) == len(original)
        if head == "matpes":
            assert sha(mat) == "91b2c484f3b5bb21701a9d0ffc7015bd622e80640a5ce54c7864f5b67d3685ac"
            donors = {identity(b.split(b"\n", 2)[1])[0] for b in original if b" weight=" in b}
            pf = pq.ParquetFile(mat)
            tasks = list(range(pf.num_row_groups))
            starts = []
            n = 0
            for i in tasks:
                starts.append(n)
                n += pf.metadata.row_group(i).num_rows
        else:
            with open("tmp/prefix.pkl", "rb") as f:
                selected.update(pickle.load(f))
            with open("tmp/draw.pkl", "rb") as f:
                draw = pickle.load(f)
            for i, (name, k) in enumerate(draw[:680000], len(original)):
                selected[name].append((k, i))
            tasks = sorted(selected, key=lambda s: (-len(selected[s]), s))
        counts = Counter()
        print("preparing", head, len(tasks))
        with get_context("fork").Pool(19) as pool:
            for group in pool.imap_unordered(process, tasks):
                counts.update(group)
        Path(f"tmp/{head}.json").write_text(
            json.dumps(dict(tasks=tasks, counts=counts), indent=2, sort_keys=True) + "\n"
        )
        print(head, counts)
