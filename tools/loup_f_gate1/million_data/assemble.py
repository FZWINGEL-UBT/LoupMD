"""Joint geometry exclusion before any TRAIN data is released. Never use panel labels for selection."""

import csv
import hashlib
import json
import pickle
import random
import re
from collections import Counter
from pathlib import Path

from boundary import heads
from census import prefix, sha

target = 1048576
limit = 327680


def loaded(head):
    info = json.loads(Path("tmp/" + head + ".json").read_text())
    print(head, info["counts"])
    for t in info["tasks"]:
        with open(f"tmp/{t}.bin", "rb") as f:
            yield from pickle.load(f)


def take(r):
    i, shard, key, uid, pid, form, *_, hashes, text = r
    assert uid not in blocked[0] and pid not in blocked[1] and form not in blocked[2]
    if uid in ids:
        skips["repeat_uid"] += 1
        return False
    if not veto.isdisjoint(hashes):
        skips["holdout_geometry"] += 1
        return False
    if not geometries.isdisjoint(hashes):
        skips["repeated_geometry"] += 1
        return False
    ids.add(uid)
    parents.add(pid)
    forms.add(form)
    geometries.update(hashes)
    return True


def emit(head, rows):
    path = Path(head + ".partial")
    ledger = Path(head + ".csv")
    with (
        path.open("wb", buffering=2**20) as out,
        ledger.open("w", newline="", buffering=2**20) as fp,
    ):
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            "frame shard key uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom reciprocal_max weight raw_mic_sha256 frame_sha256".split()
        )
        for frame, r in enumerate(rows):
            i, shard, key, uid, pid, form, family, temp, n, peak, dist, vpa, recip, hashes, text = r
            h = text.split(b"\n", 2)[1]
            weight = h.split(b" weight=")[1].decode() if b" weight=" in h else ""
            writer.writerow(
                [
                    frame,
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
                    weight,
                    hashes[0].hex(),
                    hashlib.sha256(text).hexdigest(),
                ]
            )
            out.write(text)
    krypton_fluorides = sum("Kr" in r[5] and bool(re.search("F[0-9]", r[5])) for r in rows)
    print(
        head,
        len(rows),
        sha(path),
        "unique parents",
        len({r[4] for r in rows}),
        "forms",
        len({r[5] for r in rows}),
        "temperature",
        Counter(r[7] for r in rows).most_common(10),
        "Kr-F",
        krypton_fluorides,
        "skips",
        skips,
    )
    with path.open("rb") as f:
        assert hashlib.sha256(f.read(prefix[heads.index(head)].stat().st_size)).hexdigest() == sha(
            prefix[heads.index(head)]
        )


if __name__ == "__main__":
    with open("tmp/boundary.pkl", "rb") as f:
        base, hold, blocked, vocab = pickle.load(f)
    with open("tmp/eval.pkl", "rb") as f:
        veto = {k for group in pickle.load(f).values() for hashes in group for k in hashes}
    ids, parents, forms, geometries = (set() for _ in range(4))
    skips = Counter()
    prior = [[], []]
    pool = [[], []]
    for j, head in enumerate(heads):
        n = len(base[j])
        for r in loaded(head):
            (prior if 0 <= r[0] < n else pool)[j].append(r)
        prior[j].sort(key=lambda r: r[0])
        missed = set(range(n)) - {r[0] for r in prior[j]}
        print(
            "prefix",
            head,
            len(prior[j]),
            "missing",
            len(missed),
            [base[j][i][:3] for i in sorted(missed)[:8]],
        )
        assert not missed and len(prior[j]) == n
        for i, r in enumerate(prior[j]):
            assert r[3:6] == base[j][i][:3] and take(r), (head, i, r[:6], skips)
    # Rank by previous parent occurrences first and formula occurrences second.
    rng = random.Random("loup-f-million-matpes")
    rng.shuffle(pool[0])
    by_parent = Counter()
    by_formula = Counter()

    def key(r):
        p, f = r[4:6]
        c = by_parent[p] + int(p in parents)
        d = by_formula[f] + int(f in forms)
        by_parent[p] += 1
        by_formula[f] += 1
        return c, d

    pool[0].sort(key=key)
    for r in pool[0]:
        if take(r):
            prior[0].append(r)
        if len(prior[0]) == limit:
            break
    assert len(prior[0]) >= 260000
    emit("matpes", prior[0])
    pool[0].clear()
    pool[1].sort(key=lambda r: r[0])
    krf = set(map(tuple, json.loads(Path("draw.json").read_text())["KrF"]))
    for r in pool[1]:
        if r[5] in forms and r[1:3] not in krf:
            skips["covered_formula"] += 1
            continue
        if take(r):
            prior[1].append(r)
        if len(ids) == target:
            break
    print("joint", len(ids), len(parents), len(forms))
    assert len(ids) == target
    emit("omat24", prior[1])
    Path("selection.json").write_text(
        json.dumps(
            dict(
                total=len(ids),
                parents=len(parents),
                formulas=len(forms),
                rejections=skips,
                counts={h: len(r) for h, r in zip(heads, prior)},
                distinct_geometry=True,
                forbidden_geometry_matches=0,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
