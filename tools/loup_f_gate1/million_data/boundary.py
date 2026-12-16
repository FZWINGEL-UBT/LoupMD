"""Freeze plain-text training prefix and evaluation manifests before expanding."""

import json
import pickle
from collections import Counter
from functools import lru_cache
from math import gcd
from pathlib import Path

from ase.data import atomic_numbers as Z
from ase.data import chemical_symbols as sym
from census import prefix, root, sha

heads = ("matpes", "omat24")
dev = (
    root / "loup-f-large/matpes128k/valid512.xyz",
    root / "loup-f-large/omat24_128k/validation.xyz",
)
panels = ("long120", "balance", "context", "mp", "capacity", "overlap")
evals = {
    "dev": dev,
    **{n: tuple(root / f"loup-f-{n}/panel/{h}.xyz" for h in heads) for n in panels},
}
evals["experts"] = tuple(root / f"loup-f-experts/blind/{h}.xyz" for h in heads)


@lru_cache(maxsize=400000)
def formula(z):
    c = Counter(sym[i] for i in z)
    d = gcd(*c.values())
    return "".join(f"{a}{c[a] // d}" for a in sorted(c))


def frames(path):
    with path.open("rb") as f:
        while n := f.readline():
            h = next(f)
            a = [next(f) for _ in range(int(n))]
            yield n, h, a


def identity(h):
    if b" sid=" in h:
        uid = h.split(b" sid=")[1].split()[0].decode()
        return uid, uid.split("_", 1)[0]
    return tuple(h.split(b" " + k + b"=")[1].split()[0].decode() for k in (b"matpes_id", b"mp_id"))


def rows(path, smoke=False):
    seen = set()
    count = 0
    if smoke:
        out = Path(f"smoke-{heads[prefix.index(path)]}.xyz").open("wb")
    for i, (n, h, a) in enumerate(frames(path)):
        z = bytes(sorted(Z[l.split(None, 1)[0].decode()] for l in a))
        if smoke and (i % 16 == 0 or not seen.issuperset(z)):
            out.writelines([n, h, *a])
            seen.update(z)
            count += 1
        yield *identity(h), formula(z), z
    if smoke:
        out.close()
        print("smoke", out.name, count, len(seen), sha(Path(out.name)))


if __name__ == "__main__":
    pins = {}
    hold = {}
    for group, paths in evals.items():
        for head, path in zip(heads, paths):
            pins[str(path.relative_to(root))] = sha(path)
            hold[group, head] = list(rows(path))
    base = []
    vocab = set()
    for p, d, n in zip(
        prefix,
        (
            "25d194fce6382454c00facdcc5c27acf528f3895b9ee82febec54bb4f2ed7c65",
            "15cb6f5f38af07e543eb96b07588c220631911997a0aeacf61eef9a7ec760b38",
        ),
        (131072, 135636),
    ):
        pins[str(p.relative_to(root))] = sha(p)
        assert pins[str(p.relative_to(root))] == d
        base.append(list(rows(p, True)))
        assert len(base[-1]) == n
        for *_, z in base[-1]:
            vocab.update(z)
    print("vocab", len(vocab), sorted(vocab))
    assert len(vocab) == 83
    uids, parents, formulas = [{r[i] for b in base for r in b} for i in range(3)]
    denied = [set() for _ in range(3)]
    for tag, group in hold.items():
        overlap = []
        for i, s in enumerate((uids, parents, formulas)):
            keys = {r[i] for r in group}
            overlap.append(len(keys & s))
            denied[i].update(keys - s if i == 2 else keys)
        print(tag, len(group), "uid/parent/formula overlap", overlap)
        if tag == ("long120", "omat24"):
            assert not any(overlap)
    print("blocked", list(map(len, denied)))
    assert pins == json.loads(Path("inputs.json").read_text())
    with open("tmp/boundary.pkl", "wb") as f:
        pickle.dump((base, hold, denied, vocab), f, protocol=5)
