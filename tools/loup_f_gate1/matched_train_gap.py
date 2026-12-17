#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Compare OMat24 training-pool and development errors at matched difficulty.

prepare CACHE OUT pairs the original 720,896-frame TRAIN shard mixture
with the 2,048 general development frames, without inspecting any prediction.
Run loup_f_forces CHECKPOINT omat24 OUT/pool.xyz >FIT.csv for each model.
score OUT report.csv NAME=FIT.csv[,FIT2.csv,...] ... pools errors across
fits and bootstraps whole matched sets by development formula. This is a
fit diagnostic, not an independent test or proof of a model error floor.
"""

import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from committee_train import read_forces
from thermal_teacher import digest, labels, require

TRAIN_INDEX = 'df68b307541c944978f5008739ef374c5a28a3db4bbdfea3236aeb5632d652a8'
TRAIN_XYZ = 'b688572b4aa45b114892dfe53fd6b61d7525cc50ca61d3c8c9f67ee5cb65d2a3'
GENERAL = '4447431f16875d27c9627b733f19916f90f09d7640af237c768cb10d016a9e91'
PANEL_XYZ = '5690975efd01c58038a437991269d22a8775be46dbe521e1e342fbd6d7291ba8'


def stratum(r):
    temperature = (r['temperature_K'] if 'temperature_K' in r else
                   r['source_zero_based'].split('.')[0].split('-')[1])
    n_elements = len(re.findall('[A-Z]', r['reduced_formula']))
    return int(temperature), int(r['sites']), n_elements, math.floor(4*math.log2(float(r['peak_eVA'])))


def write(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def extract(path, indices):
    blocks = {}
    with path.open('rb', buffering=1 << 20) as f:
        for i in range(max(indices)+1):
            first = next(f)
            n = int(first)+1
            if i in indices:
                blocks[i] = first + b''.join(next(f) for _ in range(n))
            else:
                for _ in range(n):
                    next(f)
    return blocks


def prepare(root, folder):
    train, panel = root/'loup-f-million/data', root/'loup-f-long120/panel'
    with require(panel/'general.csv', GENERAL).open() as f:
        dev = list(csv.DictReader(f))
    veto = {k: {r[k] for r in dev} for k in ('parent', 'reduced_formula')}
    # Sample without replacement over distinct formulas in each stratum.
    # The first eligible occurrence represents a formula. Reservoir sampling
    # avoids privileging early shards when the bucket has many candidates.
    targets = defaultdict(list)
    rng = np.random.default_rng(20261217)
    for i in rng.permutation(len(dev)):
        targets[stratum(dev[i])].append(i)
    seen = defaultdict(int)
    matches = {}
    with require(train/'omat24.csv', TRAIN_INDEX).open() as f:
        for r in csv.DictReader(f):
            key = stratum(r)
            bucket = targets.get(key)
            if not bucket or any(r[k] in avoid for k, avoid in veto.items()):
                continue
            for k, avoid in veto.items():
                avoid.add(r[k])
            seen[key] += 1
            j = seen[key]-1 if seen[key] <= len(bucket) else rng.integers(seen[key])
            if j < len(bucket):
                matches[bucket[j]] = r
    a = extract(require(panel/'omat24.xyz', PANEL_XYZ), matches)
    b = extract(require(train/'omat24.xyz', TRAIN_XYZ), {int(r['frame']) for r in matches.values()})
    folder.mkdir()
    ledger = []
    with (folder/'pool.xyz').open('xb') as f:
        for i, t in sorted(matches.items()):
            j = int(t['frame'])
            for group, index, r, data in [('dev', i, dev[i], a[i]), ('train', j, t, b[j])]:
                sha = hashlib.sha256(data).hexdigest()
                if (f' sid={r["uid"]}'.encode() not in data.splitlines()[1] or
                        (group == 'train' and sha != r['frame_sha256'])):
                    raise ValueError(f'frame identity: {group}:{index}')
                f.write(data)
                ledger.append({
                    'group': group, 'index': index, 'uid': r['uid'], 'parent': r['parent'],
                    'reduced_formula': r['reduced_formula'], 'temperature_K': stratum(r)[0],
                    'sites': r['sites'], 'peak_eVA': r['peak_eVA'], 'frame_sha256': sha,
                })
    write(folder/'pairs.csv', ledger)
    print(len(matches), 'of', len(dev), 'general frames matched; manifest', digest(folder/'pairs.csv'))


def score(folder, output, models):
    with (folder/'pairs.csv').open() as f:
        pairs = list(csv.DictReader(f))
    if any(a['group'] != 'dev' or b['group'] != 'train' or stratum(a) != stratum(b)
           for a, b in zip(pairs[::2], pairs[1::2], strict=True)):
        raise ValueError('unmatched training pool')
    for k in ('parent', 'reduced_formula'):
        train = {r[k] for r in pairs[1::2]}
        if len(train) != len(pairs)//2 or train.intersection(r[k] for r in pairs[::2]):
            raise ValueError(f'overlap by {k}')
    frame, local, z, ref, sizes, offsets, _ = labels(folder, pairs)
    pred = np.empty_like(ref)
    _, ids = np.unique([r['reduced_formula'] for r in pairs[::2]], return_inverse=True)
    count = np.bincount(ids, weights=sizes[::2])
    n = len(count)
    records = []
    pin = digest(folder/'pairs.csv')
    p = np.full(n, 1/n)
    for spec in models:
        name, csvs = spec.split('=', 1)
        paths = list(map(Path, csvs.split(',')))
        sums = np.zeros(len(frame))
        for path in paths:
            read_forces(path, frame, local, z, ref, pred)
            pred -= ref
            sums += np.einsum('ij,ij->i', pred, pred)
        sq = np.add.reduceat(sums, offsets[:-1]).reshape(-1, 2)*(1e6/(3*len(paths)))
        totals = np.stack([np.bincount(ids, weights=x) for x in sq.T], axis=1)
        dev, train = np.sqrt(totals.sum(axis=0)/count.sum())
        draws = np.empty(10000)
        rng = np.random.default_rng(20261217)
        for block in np.split(draws, 50):
            weights = rng.multinomial(n, p, len(block))
            errors = np.sqrt((weights @ totals)/(weights @ count)[:, None])
            block[:] = errors[:, 0]-errors[:, 1]
        lo, hi = np.quantile(draws, [.025, .975])
        records.append({
            'model': name, 'fits': len(paths), 'formulas': n, 'pairs': len(ids), 'atoms': int(count.sum()),
            'dev_RMSE': dev, 'train_RMSE': train, 'gap': dev-train, 'lo95': lo, 'hi95': hi,
            'panel_sha256': pin, 'predictions_sha256': ';'.join(map(digest, paths)),
        })
        print(name, f'dev {dev:.2f} train {train:.2f} gap {dev-train:.2f} [{lo:.2f},{hi:.2f}]')
    write(output, records)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(required=True)
    builder = actions.add_parser('prepare')
    builder.add_argument('root', type=Path)
    builder.add_argument('folder', type=Path)
    builder.set_defaults(action=prepare)
    scorer = actions.add_parser('score')
    scorer.add_argument('folder', type=Path)
    scorer.add_argument('output', type=Path)
    scorer.add_argument('models', nargs='+')
    scorer.set_defaults(action=score)
    args = vars(cli.parse_args())
    args.pop('action')(**args)
