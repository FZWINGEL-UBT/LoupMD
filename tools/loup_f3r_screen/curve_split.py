#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze small parent- and formula-disjoint TRAIN and DEVELOPMENT panels before fitting."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import islice
import math
from pathlib import Path
import re
import sys

import numpy as np

import report
from screen import BASE, HEADS, ROOT, digests, save

sys.path.insert(0, str(ROOT / 'tools/loup_f3r_data'))
from freeze import DOC, MASKS, check_files, require, training_blocks
from release_slice import blocks, chemistry

be = report.be
SALT = 'F3R-curve-v1:'
BUCKETS = ('general', 'rare', 'validation_low')
PHYSICS = {'Sr', 'Ti', 'O', 'Si'}


def rank(uid):
    return hashlib.sha256((SALT + uid).encode()).digest()


def identity(head, raw):
    lines = raw.splitlines()
    meta = lines[1].decode()
    if head == 'matpes':
        require(' split=train ' in meta and ' functional=PBE ' in meta, 'wrong MatPES split')
        uid = re.search(r' matpes_id=(\S+)', meta)[1]
        parent = re.search(r' mp_id=(\S+)', meta)[1]
    else:
        require(' source=dft ' in meta, 'not OMat DFT')
        uid = re.search(r' sid=(\S+)', meta)[1]
        parent = uid.split('_')[0]
    counts = Counter(line.split(None, 1)[0].decode() for line in lines[2:])
    divisor = math.gcd(*counts.values())
    formula = ''.join(f'{e}{counts[e] // divisor}' for e in sorted(counts))
    weight = re.search(r' weight=(\S+)', meta)
    return uid, parent, formula, float(weight[1]) if weight else 1.


class Boundary:
    def __init__(self):
        # Prior Hf2FeCu sensitivity frame plus independent PBEsol transfer probes.
        self.uid = set()
        self.parent = {'mp-1093742', 'mp-23339', 'mp-27852', 'mp-976181'}
        self.formula = {'Cu1Fe1Hf2', 'Br1Na1O3', 'Cl2Hg3Te2', 'B1H4Na1'}

    def add(self, uid, parent, formula):
        self.uid.add(uid)
        self.parent.add(parent)
        self.formula.add(formula)

    def contains(self, uid, parent, formula):
        return uid in self.uid or parent in self.parent or formula in self.formula


def veto(cache):
    boundary = Boundary()
    counts = {}
    for key in ('exclusion_only', 'smoke_only'):
        check_files(cache, BASE[key])
        for path in BASE[key]:
            if path.endswith('.csv'):
                with (cache/path).open(newline='') as f:
                    counts[path] = 0
                    for row in csv.DictReader(f):
                        boundary.add(row['uid'], row['parent'], row['reduced_formula'])
                        counts[path] += 1
            elif path.endswith('.xyz'):
                head = 'matpes' if 'matpes' in path else 'omat24'
                counts[path] = 0
                for raw in blocks(cache/path):
                    boundary.add(*identity(head, raw)[:3])
                    counts[path] += 1
    return boundary, counts


def development(cache, blind, boundary, elements, out):
    coverage = be.table(DOC, 'million_coverage.csv')
    selected, audit = {}, {}
    for head in HEADS:
        path = cache / BASE['development'] / f'{head}.xyz'
        panel = be.Panel(path, head, blind, coverage)
        selected[head] = []
        offsets = np.r_[0, panel.length.cumsum()]
        order = sorted(range(len(panel.rows)), key=lambda i: rank(panel.rows[i]['uid']))
        for bucket in BUCKETS:
            h, cat, subset = MASKS[bucket]
            if h != head:
                continue
            mask = panel.masks[h, cat, subset, 'full'][0]
            count = audit[bucket] = Counter()
            for i in order:
                r, a = panel.rows[i], panel.atoms[i]
                if r['stratum'] != cat:
                    continue
                source = r['source_zero_based']
                ids = r['uid'], r['parent'], r['reduced_formula']
                sites = np.flatnonzero(mask[offsets[i]:offsets[i+1]])
                if not source.startswith('validation.parquet:' if head == 'matpes' else 'val-'):
                    count['not_validation'] += 1
                elif not len(sites) or len(a) > 64:
                    count['mask_or_size'] += 1
                elif not elements[h].issuperset(a.get_chemical_symbols()):
                    count['unseen_species'] += 1
                elif boundary.contains(*ids):
                    count['excluded_or_duplicate'] += 1
                elif count['selected'] < 96:
                    require(chemistry(a)[0] == ids[2] and ids[1] == (a.info['mp_id'] if h == 'matpes'
                            else ids[0].split('_')[0]), 'panel formula/parent mismatch')
                    selected[h].append(dict(index=i, uid=ids[0], parent=ids[1], formula=ids[2],
                                            bucket=bucket, atoms=len(a), sites=sites.tolist()))
                    boundary.add(*ids)
                    count['selected'] += 1
                else:
                    count['beyond_quota'] += 1
            require(count['selected'] == 96, f'{bucket}: {count}')
        data = list(blocks(path))
        with (out / f'valid-{head}.xyz').open('xb') as f:
            for row in selected[head]:
                f.write(data[row['index']])
    return selected, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    cache, out = args.cache, args.out
    boundary, counts = veto(cache)
    blind = be.table(DOC, 'long120_blind.csv')
    # Block the WHOLE historical panel before selecting any TRAIN rows. A
    # species-preserving geometry duplicate necessarily shares reduced formula.
    train = Boundary()
    for row in blind:
        train.add(row['uid'], row['parent'], row['reduced_formula'])
    out.mkdir()
    inputs, audit, elements = {}, {}, {}
    for h, block in zip(HEADS, training_blocks()[:2], strict=True):
        pin = block['xyz']
        source = cache / pin['path']
        be.models.require_hash(source, pin['sha256'])
        seen = audit[h] = Counter()
        eligible = []
        for i, raw in enumerate(islice(blocks(source), 32768)):
            uid, parent, formula, weight = identity(h, raw)
            if int(raw.split(b'\n', 1)[0]) > 32 or weight != 1.:
                seen['size_or_weight'] += 1
            elif train.contains(uid, parent, formula) or boundary.contains(uid, parent, formula):
                seen['excluded'] += 1
            else:
                eligible.append((rank(uid), i, uid, parent, formula, raw))
        indices = []
        with (out / f'train-{h}.xyz').open('xb') as f:
            for _, i, uid, parent, formula, raw in sorted(eligible):
                if train.contains(uid, parent, formula):
                    seen['duplicate'] += 1
                elif len(indices) < 1024:
                    train.add(uid, parent, formula)
                    boundary.add(uid, parent, formula)
                    indices.append(i)
                    f.write(raw)
                    seen['selected'] += 1
                else:
                    seen['beyond_quota'] += 1
        require(len(indices) == 1024 and sum(seen.values()) == 32768, f'{h}: {seen}')
        inputs[h] = dict(source=pin, indices=indices)
        frames = report.labels(out / f'train-{h}.xyz')
        elements[h] = {e for a in frames for e in a.get_chemical_symbols()}
        require(PHYSICS <= elements[h], f'{h}: missing {PHYSICS-elements[h]}')
        print(h, seen, len(elements[h]), flush=True)
    selected, stats = development(cache, blind, boundary, elements, out)
    print(stats, flush=True)
    save(out / 'split.json', dict(train=inputs, valid=selected, exclusion_rows=counts, train_counts=audit,
                                  valid_counts=stats, species={k:sorted(v) for k,v in elements.items()},
                                  salt=SALT, digests=digests(out)))


if __name__ == '__main__':
    main()
