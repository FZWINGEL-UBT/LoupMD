#!/usr/bin/env python3
"""Recreate the 65,536 bp100 replay frames and audit curvature DEV novelty.

Usage: phonondb_replay.py WORKSPACE PHONON_RELEASE OUTPUT
The displacement split withholds formulas from the displacement training set,
not from the original MatPES/OMat24 pool. Do not call all of DEV unseen.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from phonondb_pairs import BASE, PINS, digest, formula

BLOCKS = [
    (BASE+'bp100/matpes.xyz', 315282, 16384, '88977c45ab11c74f59fbef8f4ed59bd3c15f0f5abf7459190087018ae51b52b1'),
    ('loup-f-million/data/omat24.xyz', 720896, 36864, 'b688572b4aa45b114892dfe53fd6b61d7525cc50ca61d3c8c9f67ee5cb65d2a3'),
    ('loup-f-tensor/data/extra/omat24.xyz', 32717, 1536, '47ba2f875d356af800432bb2925ff8cc696b2af937d498118ed29f267ea3cfc1'),
    ('loup-f-radial-data/extra/omat24.xyz', 131072, 6656, 'b5479e9c59fbd5a901a6963800045b78ae20333df4392d2a823fe215b3e66516'),
    ('loup-f2-data/diverse65/random/omat24.xyz', 65536, 4096, '783187bc4b8bdaf4bf93381dee2403b524486339ce7b02a0bff9e93770762a00'),
]
PANEL = 'adc93f637b264c857354e1628af30c6a7b2e6516b85a2310b6fd4c9e7cf912c8'
DROP = '175e38080c965a9a876f229d719b68d3b78280d2469b87a3ac272c3a0e461609'
OUTPUTS = {'matpes.xyz': '03864fbc89279511d7930791535723d2a5881edae8d4ee3dbde1bbd304f98ce9',
           'omat24.xyz': '9a24ea010995527974921e2c04158102d7bceb0337973100350aaf9228c0cec4'}


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f'wrong input: {path}')
    return path


def draw(path, total, seats):
    rng = random.Random(20261217 + total)
    ids = set(rng.sample(range(total), seats))
    if path.name == 'matpes.xyz':
        # Preserve the complete pretraining vocabulary for the old heads.
        first = {}
        with path.open('rb') as f:
            for i, line in enumerate(f):
                next(f)
                for _ in range(int(line)):
                    first.setdefault(next(f).split(None, 1)[0], i)
        required = set(first.values())
        ids.update(required)
        ids.difference_update(rng.sample(sorted(ids-required), len(ids)-seats))
    return ids


def pretraining(root, parents, formulas):
    manifest = BASE+'manifest.json'
    metadata = json.loads(checked(root/manifest, PINS[manifest]).read_text())
    with checked(root/BASE/'bp100/drop.csv', DROP).open() as f:
        excluded = {(r['block'], r['frame']) for r in csv.DictReader(f)}
    counts = Counter()
    for tag, block in metadata['inputs'].items():
        if tag == 'stratified':
            continue
        info = block['csv']
        with checked(root/info['path'], info['sha256']).open() as f:
            for r in csv.DictReader(f):
                if (tag, r['frame']) in excluded:
                    continue
                if r['parent'] in parents:
                    counts[r['parent']] += 1
                if r['reduced_formula'] in formulas:
                    counts[r['reduced_formula']] += 1
    return counts


def build(root, panel, output):
    with checked(panel/'index.csv', PANEL).open() as f:
        dev = [r for r in csv.DictReader(f) if r['split'] == 'dev']
    parents = {r['parent'] for r in dev}
    formulas = {r['reduced_formula'] for r in dev}
    full = pretraining(root, parents, formulas)
    replay = Counter()
    with (output/'matpes.xyz').open('xb') as mat, (output/'omat24.xyz').open('xb') as omat:
        for name, total, seats, pin in BLOCKS:
            path = checked(root/name, pin)
            ids = draw(path, total, seats)
            dest = mat if path.name == 'matpes.xyz' else omat
            with path.open('rb') as f:
                for i, line in enumerate(f):
                    header = next(f)
                    if i not in ids:
                        for _ in range(int(line)):
                            next(f)
                        continue
                    dest.write(line)
                    dest.write(header)
                    species = []
                    for _ in range(int(line)):
                        atom = next(f)
                        dest.write(atom)
                        species.append(atom.split(None, 1)[0].decode())
                    form = formula(species)
                    if form in formulas:
                        replay[form] += 1
                    mp = re.search(rb' mp_id=(mp-\d+)\b', header)
                    if mp and mp[1].decode() in parents:
                        replay[mp[1].decode()] += 1
    for name, pin in OUTPUTS.items():
        checked(output/name, pin)
    with (output/'exposure.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['parent', 'formula', 'bp100_parent', 'bp100_formula', 'replay_parent', 'replay_formula'])
        for r in dev:
            p, s = r['parent'], r['reduced_formula']
            if replay[p] > full[p] or replay[s] > full[s]:
                raise ValueError(f'inconsistent provenance at {p}')
            writer.writerow([p, s, full[p], full[s], replay[p], replay[s]])
    for name, counts in [('bp100', full), ('replay', replay)]:
        print(name, 'DEV matches:', len(parents.intersection(counts)), 'parents,',
              len(formulas.intersection(counts)), 'formulas')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('workspace', type=Path)
    cli.add_argument('panel', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp)/'staged'
        staged.mkdir()
        build(args.workspace, args.panel, staged)
        staged.rename(args.output)


if __name__ == '__main__':
    main()
