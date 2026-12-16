"""OMat24 (Barroso-Luque et al., arXiv:2410.12771), CC BY 4.0, 241018 TRAIN only."""

import hashlib
import json
import os
import pickle
import zlib
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import lmdb
import orjson

root = Path(os.environ["LOUPF_DATA_ROOT"])
bal = root / "loup-f-balance/data"
raw = Path(os.environ["LOUPF_TRAIN_LMDB"])
mat = root / "loup-f-qualify/Prototype/train.parquet"
prefix = [root / "loup-f-overlap/coverage/train.xyz", bal / "omat24.xyz"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


sources = json.loads(Path("members.json").read_text())
names = sorted(sources)


def read(row):
    return orjson.loads(zlib.decompress(row))


def scan(name):
    src = sources[name]
    path = raw / name
    assert (
        src["split"] == "train"
        and "/241018/omat/train/" in src["url"]
        and sha(path) == src["sha256"]
    )
    counts = Counter()
    groups = defaultdict(list)
    inherited = []
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for k, b in txn.cursor():
            if not k.isdigit():
                continue
            counts["raw"] += 1
            r = read(b)
            z = r["numbers"]
            n = len(z)
            data = r["data"]
            pid = data["parent_id"]
            agm = pid.split("_", 1)[0]
            assert (
                data["task_type"] == "Static"
                and data["calc_id"] == src["calc_id"]
                and data["sid"].startswith(pid + "_")
                and agm.startswith("agm")
                and agm[3:].isdigit()
            )
            if data["sid"] in slots:
                inherited.append((int(k), slots[data["sid"]]))
            if 36 in z and 9 in z:
                counts["KrF_raw"] += 1
            if not 2 <= n <= 64 or not data["parent_prototype_label"]:
                continue
            if (
                r["pbc"] != [True] * 3
                or not -30 <= r["energy"] / n <= 5
                or max(map(abs, r["stress"])) > 2
            ):
                continue
            peak = max(x * x + y * y + w * w for x, y, w in r["forces"]) ** 0.5
            if not peak <= 150:
                continue
            counts["prefiltered"] += 1
            if 36 in z and 9 in z:
                counts["KrF_prefiltered"] += 1
            groups[int(agm[3:]), bytes(sorted(z))].append((int(k), peak))
    assert counts["raw"] == src["rows"]
    counts["groups"] = len(groups)
    with open("tmp/" + name + ".pkl", "wb") as f:
        pickle.dump((src["sha256"], dict(groups)), f, protocol=5)
    return counts, inherited


if __name__ == "__main__":
    # Recover prefix keys by exact UID during the TRAIN census; no private key map.
    with open("tmp/boundary.pkl", "rb") as f:
        base, _, _, _ = pickle.load(f)
    slots = {r[0]: i for i, r in enumerate(base[1])}
    total = defaultdict(Counter)
    selected = {}

    with get_context("fork").Pool(18) as pool:
        for name, (c, keys) in zip(names, pool.imap(scan, names), strict=True):
            total[sources[name]["sampling_K"]].update(c)
            if keys:
                selected[name] = keys
    assert sorted(slot for keys in selected.values() for _, slot in keys) == list(
        range(len(base[1]))
    )
    with open("tmp/prefix.pkl", "wb") as f:
        pickle.dump(selected, f, protocol=5)
    print(dict(total))
    Path("census.json").write_text(json.dumps(total, indent=2, sort_keys=True) + "\n")
