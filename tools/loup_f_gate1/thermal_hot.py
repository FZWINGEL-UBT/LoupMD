#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched high-temperature exposure on OMat24 TRAIN (arXiv:2410.12771).

Use the --hot index from thermal_pool.py. This tests curation of available
DFT labels, not prediction of unknown labels. Exact same parents, trajectories,
order and sizes for all three variants. Hold out the thermal_teacher reserve.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from thermal_pool import HOT, RESERVE_INDEX
from thermal_teacher import digest, require, save, serialize

POOL = 'cb2002cc01b46ed7580be452250edfb769db36a421faafd35fad8484c7773df8'
PARENTS, STEPS = 2048, 4


def rank(key):
    return hashlib.sha256(('hot66:'+key).encode()).digest()


def pick(index, reserve):
    with require(reserve, RESERVE_INDEX).open() as f:
        withheld = list(csv.DictReader(f))
    veto = {k: {r[k] for r in withheld} for k in ('parent', 'trajectory', 'reduced_formula', 'raw_mic_sha256')}
    groups = defaultdict(list)
    with require(index, POOL).open() as f:
        for r in csv.DictReader(f):
            if any(r[k] in banned for k, banned in veto.items()):
                raise ValueError(f'overlap with thermal reserve: {r["uid"]}')
            groups[r['parent']].append(r)
    available = [p for p, rows in groups.items() if len(rows) >= STEPS]
    if len(available) < PARENTS:
        raise ValueError('insufficient distinct TRAIN parents')
    arms = {'random': [], 'stratified': [], 'contact': []}
    for p in sorted(available, key=rank)[:PARENTS]:
        rows = sorted(groups[p], key=lambda x: int(x['step']))
        if (len({(r['trajectory'], r['sites'], r['reduced_formula']) for r in rows}) != 1
                or len({r['step'] for r in rows}) != len(rows)):
            raise ValueError('ambiguous trajectory')
        arms['random'].extend(sorted(rows, key=lambda x: rank(x['uid']))[:STEPS])
        for j in range(STEPS):
            block = rows[j*len(rows)//STEPS:(j+1)*len(rows)//STEPS]
            arms['stratified'].append(min(block, key=lambda x: rank(x['uid'])))
            # Target rare high-force endpoints first, then peak force.
            arms['contact'].append(max(block, key=lambda x: (int(x['high_rare_sites']), float(x['peak_eVA']))))
    return arms


def build(root, raw, index, reserve, out):
    arms = pick(index, reserve)
    unique = {r['uid']: r for rows in arms.values() for r in rows}
    data = serialize(root, raw, list(unique.values()), HOT)
    frames = dict(zip(unique, data, strict=True))
    out.mkdir()
    audit = {'pool_sha256': POOL, 'reserve_sha256': RESERVE_INDEX, 'union': len(unique)}
    names = []
    for name, rows in arms.items():
        ids = {r['uid'] for r in rows}
        if len(ids) != STEPS*PARENTS or len({r['raw_mic_sha256'] for r in rows}) != len(ids):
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
    build(**{k: p.resolve() for k, p in vars(cli.parse_args()).items()})
