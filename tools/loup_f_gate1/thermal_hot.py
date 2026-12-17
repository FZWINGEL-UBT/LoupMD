#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched trajectory exposure on OMat24 TRAIN (arXiv:2410.12771).

Use the --hot index from thermal_pool.py. This tests curation of available
DFT labels, not prediction of unknown labels. Exact same parents, trajectories,
order and sizes for all three variants. Hold out the thermal_teacher reserve.
With --expand, use thermal_pool.py --expand instead. Compare random and
temporal quartiles to covering the variation in complete DFT force vectors
within a trajectory. This uses known labels, not unlabeled active learning.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from thermal_pool import EXPANDED, HOT, HOT_POOL, RESERVE_INDEX
from thermal_teacher import digest, require, save, serialize

PARENTS, STEPS = 2048, 4
EXPANDED_POOL = '412e8888a56e09cc0120b032531416c4a4bbd04a52c3c52ad25cb88bd4e82148'
EXPANDED_PARENTS = 16384


def rank(key):
    return hashlib.sha256(('hot66:'+key).encode()).digest()


def cover(forces):
    # Farthest-first traversal (Gonzalez, 1985, doi:10.1016/0304-3975(85)90224-5).
    # Start near the mean, not the most extreme snapshot. Site order and
    # Cartesian axes must correspond within a trajectory; never cross parents.
    def distance(x):
        diff = forces - x
        return np.einsum('ij,ij->i', diff, diff)

    i = int(distance(forces.mean(axis=0)).argmin())
    nearest = np.full(len(forces), np.inf)
    chosen = []
    for _ in range(STEPS):
        chosen.append(i)
        np.minimum(nearest, distance(forces[i]), out=nearest)
        nearest[i] = -1  # Keep equal-force states distinct, even at zero distance.
        i = int(nearest.argmax())
    return chosen


def trajectories(index, reserve, pin, count):
    with require(reserve, RESERVE_INDEX).open() as f:
        withheld = list(csv.DictReader(f))
    veto = {k: {r[k] for r in withheld} for k in ('parent', 'trajectory', 'reduced_formula', 'raw_mic_sha256')}
    lengths = Counter()
    with require(index, pin).open() as f:
        for r in csv.DictReader(f):
            if any(r[k] in banned for k, banned in veto.items()):
                raise ValueError(f'overlap with thermal reserve: {r["uid"]}')
            lengths[r['parent'], r['trajectory']] += 1
    # Some AGM parents have several trajectories. Choose one by hash, not
    # length, source or force magnitude, before looking at individual steps.
    available = {}
    for (p, t), n in lengths.items():
        if n >= STEPS and (p not in available or rank(t) < rank(available[p])):
            available[p] = t
    if len(available) < count:
        raise ValueError('insufficient distinct TRAIN parents')
    return {p: available[p] for p in sorted(available, key=rank)[:count]}


def select(raw, index, parents, expanded):
    # All steps of a trajectory lie in one LMDB in the pinned archives.
    # Bound memory by one member, then restore randomized parent order.
    by_parent = {}
    if expanded:
        import lmdb
        import orjson
        import zlib
    with index.open() as f:
        for member, lines in groupby(csv.DictReader(f), key=lambda r: r['member']):
            groups = defaultdict(list)
            for r in lines:
                if parents.get(r['parent']) == r['trajectory']:
                    groups[r['parent']].append(r)
            if not groups:
                continue
            if expanded:
                # The pool pins each compressed row. serialize() independently
                # verifies the complete member and the selected periodic images.
                with lmdb.open(str(raw/member), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
                    for rows in groups.values():
                        numbers = None
                        for r in rows:
                            data = txn.get(r['key'].encode())
                            if hashlib.sha256(data).hexdigest() != r['raw_row_sha256']:
                                raise ValueError('changed TRAIN row')
                            frame = orjson.loads(zlib.decompress(data))
                            if numbers is not None and numbers != frame['numbers']:
                                raise ValueError('changed site order')
                            numbers = frame['numbers']
                            r['forces'] = frame['forces']
            for p, rows in groups.items():
                rows.sort(key=lambda r: int(r['step']))
                if (p in by_parent or len(rows) < STEPS or len({r['step'] for r in rows}) != len(rows)
                        or len({(r['sites'], r['reduced_formula']) for r in rows}) != 1):
                    raise ValueError('ambiguous trajectory')
                random = sorted(rows, key=lambda r: rank(r['uid']))[:STEPS]
                stratified, target = [], []
                for j in range(STEPS):
                    block = rows[j*len(rows)//STEPS:(j+1)*len(rows)//STEPS]
                    stratified.append(min(block, key=lambda r: rank(r['uid'])))
                    if not expanded:
                        target.append(max(block, key=lambda r: (int(r['high_rare_sites']), float(r['peak_eVA']))))
                if expanded:
                    forces = np.asarray([r.pop('forces') for r in rows]).reshape(len(rows), -1)
                    target = [rows[i] for i in cover(forces)]
                by_parent[p] = random, stratified, target
    names = ('random', 'stratified', 'cover' if expanded else 'contact')
    return {name: [r for p in parents for r in by_parent[p][i]] for i, name in enumerate(names)}


def build(root, raw, index, reserve, out, expand):
    pin, count, manifests = (EXPANDED_POOL, EXPANDED_PARENTS, EXPANDED) if expand else (HOT_POOL, PARENTS, HOT)
    parents = trajectories(index, reserve, pin, count)
    arms = select(raw, index, parents, expand)
    unique = {r['uid']: r for rows in arms.values() for r in rows}
    data = serialize(root, raw, list(unique.values()), manifests)
    frames = dict(zip(unique, data, strict=True))
    out.mkdir()
    audit = {'pool_sha256': pin, 'reserve_sha256': RESERVE_INDEX, 'union': len(unique)}
    names = []
    for name, rows in arms.items():
        ids = {r['uid'] for r in rows}
        if len(ids) != STEPS*count or len({r['raw_mic_sha256'] for r in rows}) != len(ids):
            raise ValueError('duplicate within arm')
        if any((r['parent'], r['sites']) != (c['parent'], c['sites']) for r, c in zip(rows, arms['random'], strict=True)):
            raise ValueError('unmatched parent or size')
        with (out/f'{name}.xyz').open('xb') as f:
            f.writelines(frames[r['uid']] for r in rows)
        with (out/f'{name}.csv').open('x') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        names.extend([f'{name}.xyz', f'{name}.csv'])
        pairs = defaultdict(set)
        for r in rows:
            for k in r['pairs'].split():
                pairs[k].add(r['parent'])
        audit[name] = {
            'frames': len(rows), 'atoms': sum(int(r['sites']) for r in rows),
            'parents': len({r['parent'] for r in rows}), 'formulas': len({r['reduced_formula'] for r in rows}),
            'families': len({r['family'] for r in rows}), 'high': sum(float(r['peak_eVA']) >= 5 for r in rows),
            'endpoints': sum(int(r['high_rare_sites']) for r in rows), 'rare_pairs': len(pairs),
            'repeated_pairs': sum(len(p) >= 2 for p in pairs.values()), 'large': sum(int(r['sites']) > 64 for r in rows),
            'xyz_sha256': digest(out/f'{name}.xyz'), 'index_sha256': digest(out/f'{name}.csv'),
        }
        print(name, audit[name])
    (out/'selection.json').write_text(json.dumps(audit, sort_keys=True, indent=2)+'\n')
    save(out, names+['selection.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'raw', 'index', 'reserve', 'out'):
        cli.add_argument(arg, type=Path)
    cli.add_argument('--expand', action='store_true', help='use the 1000 K + relaxation index and force coverage')
    args = vars(cli.parse_args())
    build(expand=args.pop('expand'), **{k: p.resolve() for k, p in args.items()})
