"""One unique AGM per sampled structure except extremely rare Kr-F chemistry.
Give priority to uncovered reduced formulas and order siblings in deterministic
rounds. Shuffle parent choices independently of shard order and labels.
"""

import json
import pickle
import random
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

from boundary import formula
from census import names, sources


def load(name):
    with open("tmp/" + name + ".pkl", "rb") as f:
        pin, groups = pickle.load(f)
    assert pin == sources[name]["sha256"]
    rng = random.Random("million:" + name)
    rows = []
    counts = Counter()
    temp = sources[name]["sampling_K"]
    for (agm, z), keys in groups.items():
        rare = 36 in z and 9 in z
        if agm in prior or agm in veto:
            counts["prior_or_blocked_parent"] += 1
            continue
        if not vocab.issuperset(z):
            counts["vocabulary"] += 1
            continue
        form = formula(z)
        if form in blocked:
            counts["formula"] += 1
            continue
        keys = [k for k, p in keys if p <= 50]
        if not keys:
            counts["force"] += 1
            continue
        if not rare:
            keys = [rng.choice(keys)]
        for k in keys:
            rows.append((agm, form, temp, name, k, rare))
    return rows, counts


if __name__ == "__main__":
    with open("tmp/boundary.pkl", "rb") as f:
        base, hold, (uids, parents, blocked), vocab = pickle.load(f)
    prior = {int(r[1][3:]) for r in base[1]}
    veto = {int(p[3:]) for p in parents if p.startswith("agm")}
    seen = {r[2] for b in base for r in b}
    stats = Counter()
    rows = []
    with get_context("fork").Pool(14) as pool:
        for group, c in pool.imap(load, names):
            stats.update(c)
            rows.extend(group)
    print("eligible", len(rows), stats)
    rng = random.Random("loup-f-million-v1")
    rng.shuffle(rows)
    used = set()
    form_counts = Counter()
    buckets = defaultdict(list)
    rare = []
    for agm, form, temp, name, k, krf in rows:
        if krf:
            rare.append((name, k))
            continue
        if agm in used:
            continue
        used.add(agm)
        rank = form_counts[form] + int(form in seen)
        form_counts[form] += 1
        buckets[rank, temp].append((name, k))
    print("parents", len(used), "formulas", len(form_counts), "KrF", rare)
    temps = (300, 500, 1000)
    draw = rare.copy()
    for rank in sorted({i for i, t in buckets}):
        lists = [buckets[rank, t] for t in temps]
        for i in range(max(map(len, lists))):
            for ls in lists:
                if i < len(ls):
                    draw.append(ls[i])
    # Keep the reserve in order; quality and geometry filters may skip candidates.
    print(
        "draw", len(draw), "first 650k", Counter(sources[n]["sampling_K"] for n, k in draw[:650000])
    )
    Path("draw.json").write_text(
        json.dumps(
            dict(
                prefiltered=len(rows),
                rejected=stats,
                distinct_parents_excluding_KrF=len(used),
                formulas_excluding_KrF=len(form_counts),
                KrF=rare,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    with open("tmp/draw.pkl", "wb") as f:
        pickle.dump(draw, f, protocol=5)
