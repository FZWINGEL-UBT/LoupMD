#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze a TRAIN-only projection sample and disjoint public development masks.

MatPES PBE (arXiv:2503.04070), OMat24 (arXiv:2410.12771). Read archived
metadata for exclusions, not the independent evaluation labels. No model calls.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from freeze import DOC, HEADS, MASKS, PLAN, check_files, million, require, training_blocks
from release_slice import be, blocks

SALT = 'F3R-response-1:'
PREFIX = 65536
PER_HEAD = 2048
CURVE = {
    'train-matpes.xyz': '215b2336b6db91611a1914e4a12e474084e41f62cba83828ad83cd1957c782fc',
    'train-omat24.xyz': 'cedb849edc14ed374e9ff10cbd4b6f13ec7b083a851892567043b9a3ea86cd4d',
    'valid-matpes.xyz': '1f3b51aa6a084519d4250577b338d8f6aa4f8d2791152c7f403a6305b5018f4c',
    'valid-omat24.xyz': 'da6f5cb3027853db02dc15a65c02293e29af6697dfcd596f243f1886b9473fd9',
}
TRANSFER = {
    'train.xyz': '4f83b4f134fcc8f486090746b9487aca12f8012f7a16ea5bac1210d70cb9262b',
    'hold.xyz': '02a6f3fe5e2aa54e9da9e6acc26b509e88eaa428a39ea6c1022d140f49cd30c8',
}


def identity(raw):
    lines = raw.splitlines()
    ids = {k.decode(): v.decode() for k, v in re.findall(rb'\b(sid|matpes_id|mp_id)=([^ ]+)', lines[1])}
    uid = ids.get('sid') or ids.get('matpes_id') or ids['mp_id']
    parent = ids.get('mp_id', uid.split('_')[0])
    count = Counter(line.split(None, 1)[0].decode() for line in lines[2:])
    divisor = math.gcd(*count.values())
    formula = ''.join(f'{z}{count[z]//divisor}' for z in sorted(count))
    return uid, parent, formula


class Boundary:
    def __init__(self):
        self.uids, self.parents, self.formulas = set(), set(), set()

    def add(self, uid, parent, formula):
        self.uids.add(uid)
        self.parents.add(parent)
        self.formulas.add(formula)

    def intersects(self, uid, parent, formula):
        return uid in self.uids or parent in self.parents or formula in self.formulas


def exclusions(cache):
    blocked = Boundary()
    for folder, pins in [('loup-f3r-curve/split', CURVE), ('loup-f3r-gym/transfer01', TRANSFER),
                         ('', PLAN['smoke_only'])]:
        check_files(cache / folder, pins)
        for name in pins:
            for raw in blocks(cache / folder / name):
                blocked.add(*identity(raw))
    recent = cache / 'loup-f3r-data/ids-v1/selection.json'
    million.require_hash(recent, 'f0eb1b808fb0a048e3b693f487954fd867788270eed37e0e3d592981886ee59a')
    for group in json.loads(recent.read_text()).values():
        for row in group:
            blocked.add(row['uid'], row['parent'], row['formula'])
    for path, digest in PLAN['exclusion_only'].items():
        if path.endswith(('/records.csv', '/pool.csv')):
            million.require_hash(cache / path, digest)
            with (cache / path).open(newline='') as stream:
                for r in csv.DictReader(stream):
                    blocked.add(r['uid'], r['parent'], r['reduced_formula'])
    return blocked


def history(cache, blind):
    """Stream only indices, not 2M structures. Match B0's released order including drops."""
    pins = PLAN['docs_sha256']
    purge = json.loads(million.load('holdout_purge.json', pins['holdout_purge.json']))
    growth = json.loads(million.load('growth.json', pins['growth.json']))
    drop = 'bp100/drop.csv'
    path = cache / PLAN['purge'] / drop
    million.require_hash(path, purge['outputs'][drop])
    with path.open(newline='') as stream:
        removed = {(r['block'], r['frame']) for r in csv.DictReader(stream)}
    sources = dict(purge['inputs'], growth_random={
        'csv': {'path': PLAN['growth']+'/random/omat24.csv', 'sha256': growth['random']['sha256']['omat24.csv']}})
    panel, overlap = Boundary(), Boundary()
    for r in blind:
        panel.add(r['uid'], r['parent'], r['reduced_formula'])
    candidates = {h: [] for h in HEADS}
    counts = Counter()
    for name in ['matpes_million', 'matpes_targeted', *PLAN['training_order'][1:]]:
        head = 'matpes' if name.startswith('matpes') else 'omat24'
        pin = sources[name]['csv']
        path = cache / pin['path']
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            def lines():
                for raw in stream:
                    digest.update(raw)
                    yield raw.decode()
            reader = csv.reader(lines())
            header = next(reader)
            require(header[:6] == ['frame', 'shard', 'key', 'uid', 'parent', 'reduced_formula'], path)
            sha = header.index('frame_sha256')
            for i, row in enumerate(reader):
                frame, shard, _, uid, parent, formula = row[:6]
                require(i == int(frame) and shard.startswith('train'), (name, i, shard))
                if (name, frame) in removed:
                    continue
                if panel.intersects(uid, parent, formula):
                    overlap.add(uid, parent, formula)
                j = counts[head]
                counts[head] += 1
                if j < PREFIX and int(row[8]) <= 64:
                    candidates[head].append((uid, parent, formula, j, row[sha]))
        require(digest.hexdigest() == pin['sha256'], path)
    require(counts['matpes'] == PLAN['exposure']['matpes_base'] and
            sum(counts.values()) == PLAN['exposure']['available'], counts)
    return candidates, panel, overlap


def prepare(cache, out):
    blind = be.table(DOC, 'long120_blind.csv')
    coverage = be.table(DOC, 'million_coverage.csv')
    blocked = exclusions(cache)
    candidates, panel, history_hits = history(cache, blind)
    files = {}
    def emit(name, path, selected):
        chosen = {r['frame']: r for r in selected}
        require(len(chosen) == len(selected) > 0, name)
        with (out / name).open('xb') as dest:
            for i, raw in enumerate(blocks(path)):
                if i not in chosen:
                    continue
                r = chosen.pop(i)
                require(identity(raw) == (r['uid'], r['parent'], r['reduced_formula']), r)
                if 'sha256' in r:
                    require(hashlib.sha256(raw).hexdigest() == r['sha256'], r)
                r['atoms'] = int(raw.partition(b'\n')[0])
                dest.write(raw)
                if not chosen:
                    break
        require(not chosen, name)
        files[name] = be.cf.sha256(out / name)

    result = dict(salt=SALT, prefix=PREFIX, train={}, dev={}, files=files, history={})
    for head, source in zip(HEADS, training_blocks()[:2], strict=True):
        selected = []
        for uid, parent, formula, frame, digest in sorted(candidates[head], key=lambda r:
                hashlib.sha256((SALT+r[0]).encode()).digest()):
            if blocked.intersects(uid, parent, formula) or panel.intersects(uid, parent, formula):
                continue
            blocked.add(uid, parent, formula)
            selected.append(dict(frame=frame, uid=uid, parent=parent, reduced_formula=formula, sha256=digest))
            if len(selected) == PER_HEAD:
                break
        require(len(selected) == PER_HEAD, head)
        selected.sort(key=lambda r: r['frame'])
        emit(f'train-{head}.xyz', cache / source['xyz']['path'], selected)
        result['train'][head] = selected

    for head in HEADS:
        path = cache / PLAN['development'] / (head+'.xyz')
        p = be.Panel(path, head, blind, coverage)
        start = np.r_[0, p.length.cumsum()]
        selected = []
        for bucket in ('general', 'rare', 'validation_low'):
            if MASKS[bucket][0] != head:
                continue
            mask = p.masks[(*MASKS[bucket], 'full')][0]
            counts = Counter()
            for i, r in enumerate(p.rows):
                sites = np.flatnonzero(mask[start[i]:start[i+1]])
                if not len(sites) or not r['source_zero_based'].startswith('val-' if head == 'omat24' else 'validation.parquet:'):
                    continue
                uid, parent, formula = r['uid'], r['parent'], r['reduced_formula']
                counts['upstream_validation'] += 1
                if uid in history_hits.uids or parent in history_hits.parents:
                    counts['history_uid_or_parent'] += 1
                    continue
                if blocked.intersects(uid, parent, formula):
                    counts['other_exclusions'] += 1
                    continue
                blocked.add(uid, parent, formula)
                seen = formula in history_hits.formulas
                counts['retained'] += 1
                counts['seen_formula'] += int(seen)
                counts['sites'] += len(sites)
                selected.append(dict(frame=i, uid=uid, parent=parent, reduced_formula=formula,
                                     bucket=bucket, sites=sites.tolist(), history_formula=seen))
            require(counts['retained'] >= 32, (bucket, counts))
            result['history'][bucket] = dict(counts)
        selected.sort(key=lambda r: r['frame'])
        emit(f'dev-{head}.xyz', path, selected)
        result['dev'][head] = selected
    (out / 'split.json').write_text(json.dumps(result, sort_keys=True)+'\n')
    print(json.dumps(result['history']), files, be.cf.sha256(out / 'split.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    prepare(args.cache, args.output)
