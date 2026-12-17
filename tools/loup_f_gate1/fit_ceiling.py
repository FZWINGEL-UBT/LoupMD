#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fixed-support fitting diagnostic, not a new held-out set.

Run `fit_ceiling.py CACHE MATCHED FRESH` after `matched_train_gap.py prepare`.
Every prefix contains the identical TRAIN side of that match. Never include
its DEV side. Complete elemental support before filling with a uniform draw
without replacement. The 2:1 mixture gives 24, 192, 1536 full batches of
256. At 24576 updates the corresponding epochs are 1024, 128 and 16.

Sources: OMat24 (Barroso-Luque et al., arXiv:2410.12771), MatPES PBE
(Kaplan et al., arXiv:2503.04070). Use the existing purged training releases.
"""

import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
from matched_train_gap import TRAIN_XYZ, write
from thermal_teacher import digest, require

MATPES = '88977c45ab11c74f59fbef8f4ed59bd3c15f0f5abf7459190087018ae51b52b1'
PANEL = '4051945d66575ba2698485941245041b3712f5cd2e94922ab599075984998caf'
PAIRS = 'c6f2ec8e4ee4997b48e99665747b2ace272a9ed4d29843cd970a6b377e7f0860'
SIZES = (4096, 32768, 262144)


def select(path, head, veto, anchors, folder):
    ordered = head == 'omat24'
    sizes = [n if ordered else n // 2 for n in SIZES]
    rng = np.random.default_rng(20261217 if ordered else 20261218)
    offsets, cover, eligible = [], [], []
    seen, species = set(), set()
    with path.open('rb', buffering=1 << 20) as f:
        while first := f.readline():
            i = len(offsets)
            offsets.append(f.tell()-len(first))
            header = next(f)
            uid = header.split(b' sid=' if ordered else b' mp_id=', 1)[1].split()[0].decode()
            parent = uid.split('_', 1)[0]
            counts = Counter(next(f).split(b' ', 1)[0].decode() for _ in range(int(first)))
            divisor = math.gcd(*counts.values())
            formula = ''.join(f'{s}{n//divisor}' for s, n in sorted(counts.items()))
            if parent in veto['parent'] or formula in veto['reduced_formula']:
                if i in anchors:
                    raise ValueError(f'{path}:{i}: reserved TRAIN anchor')
                continue
            # The pinned releases have already undergone geometry deduplication.
            # MatPES can have multiple geometries per mp_id, so check matpes_id.
            key = uid if ordered else header.split(b' matpes_id=', 1)[1].split()[0]
            if key in seen:
                raise ValueError(f'{path}:{i}: repeated ID {key}')
            seen.add(key)
            if i in anchors:
                if uid != anchors[i]['uid'] or formula != anchors[i]['reduced_formula']:
                    raise ValueError(f'{path}:{i}: wrong TRAIN anchor')
            elif not species.issuperset(counts):
                cover.append(i)
            else:
                eligible.append(i)
            species.update(counts)
        offsets.append(f.tell())
        if ordered and len(species) != 83:
            raise ValueError('incomplete OMat24 vocabulary')
        indices = list(anchors) + cover
        if len(indices) > sizes[0]:
            raise ValueError('cannot fit elemental coverage and anchors')
        indices.extend(map(int, rng.choice(eligible, sizes[-1]-len(indices), replace=False)))
        payloads = {}
        for i in sorted(indices):
            f.seek(offsets[i])
            data = f.read(offsets[i+1]-offsets[i])
            if i in anchors and hashlib.sha256(data).hexdigest() != anchors[i]['frame_sha256']:
                raise ValueError(f'wrong TRAIN bytes at {i}')
            payloads[i] = data
    rows = []
    for size in sizes:
        out = folder/f'{head}-{size}.xyz'
        with out.open('xb') as f:
            for i in indices[:size]:
                f.write(payloads[i])
        rows.append({
            'file': out.name, 'frames': size, 'anchors': len(anchors), 'coverage_frames': len(cover),
            'species': len(species), 'eligible': len(seen), 'sha256': digest(out),
        })
        print(out.name, rows[-1])
    return rows


def prepare(root, matched, folder):
    with require(root/'loup-f-long120/panel/reserved.csv', PANEL).open() as f:
        panel = list(csv.DictReader(f))
    veto = {k: {r[k] for r in panel} for k in ('parent', 'reduced_formula')}
    with require(matched/'pairs.csv', PAIRS).open() as f:
        anchors = {int(r['index']): r for r in csv.DictReader(f) if r['group'] == 'train'}
    if len(anchors) != 2046:
        raise ValueError('wrong number of TRAIN anchors')
    folder.mkdir()
    omat = require(root/'loup-f-million/data/omat24.xyz', TRAIN_XYZ)
    matpes = require(root/'loup-f2-data/independent/purge/release/bp100/matpes.xyz', MATPES)
    rows = select(omat, 'omat24', veto, anchors, folder) + select(matpes, 'matpes', veto, {}, folder)
    write(folder/'selection.csv', rows)
    with (folder/'inputs.sha256').open('x') as f:
        for r in rows:
            print(r['sha256'], r['file'], sep='  ', file=f)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'matched', 'folder'):
        cli.add_argument(name, type=Path)
    prepare(**vars(cli.parse_args()))
