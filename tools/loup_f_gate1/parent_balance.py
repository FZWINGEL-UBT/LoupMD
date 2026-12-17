#!/usr/bin/env python3
"""Reweight bp100 MatPES TRAIN by parent exposure without changing the draws.

For --force-sites 12 the unnormalised force contribution of a frame is
proportional to weight * sites. Cap the sum over one MP parent, then restore
the total across the TRAIN pool. This is not a per-epoch guarantee: the
trainer draws low-force replay independently. The native frame weight also
applies to the E0 fit and energy/stress losses. No reference error is used.
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from phonondb_pairs import BASE, PINS, digest
from phonondb_replay import BLOCKS, DROP, checked

WEIGHT = re.compile(rb'(?<=\s)weight=(\S+)')


def records(root):
    path = BASE + 'manifest.json'
    manifest = json.loads(checked(root/path, PINS[path]).read_text())
    with checked(root/BASE/'bp100/drop.csv', DROP).open() as f:
        excluded = {(r['block'], r['frame']) for r in csv.DictReader(f)}
    for tag in ('matpes_million', 'matpes_targeted'):
        info = manifest['inputs'][tag]['csv']
        with checked(root/info['path'], info['sha256']).open() as f:
            for row in csv.DictReader(f):
                if (tag, row['frame']) not in excluded:
                    yield row


def balance(root, out, cap):
    mass = Counter()
    for r in records(root):
        mass[r['parent']] += float(r.get('weight') or 1) * int(r['sites'])
    total = math.fsum(mass.values())
    scale = total / math.fsum(min(v, cap) for v in mass.values())
    src, count, _, pin = BLOCKS[0]
    actual = Counter()
    with checked(root/src, pin).open('rb') as f, (out/'matpes.xyz').open('xb') as g:
        for i, (n, r) in enumerate(zip(f, records(root), strict=True), 1):
            header = next(f)
            sites = int(n)
            parent = r['parent']
            atoms = b''.join(next(f) for _ in range(sites))
            if sites != int(r['sites']) or hashlib.sha256(n+header+atoms).hexdigest() != r['frame_sha256']:
                raise ValueError(f'frame {i}: identity or geometry mismatch')
            field = WEIGHT.search(header)
            old = float(field[1]) if field else 1.
            if not math.isclose(old, float(r.get('weight') or 1), rel_tol=1e-8):
                raise ValueError(f'frame {i}: weight mismatch')
            new = old * min(1., cap/mass[parent]) * scale
            actual[parent] += new * sites
            value = f'weight={new:.17g}'.encode()
            if field:
                header = header[:field.start()] + value + header[field.end():]
            else:
                header = header.rstrip(b'\n') + b' ' + value + b'\n'
            g.write(n)
            g.write(header)
            g.write(atoms)
    if i != count or not math.isclose(math.fsum(actual.values()), total, rel_tol=1e-8):
        raise ValueError('frame count or total weighted site count changed')
    meta = {
        'parent_site_cap': cap, 'renormalization': scale, 'frames': i, 'parents': len(mass),
        'clipped': sum(v > cap for v in mass.values()), 'weighted_sites': total,
        'max_before': max(mass.values()), 'max_after': max(actual.values()),
        'source_sha256': pin, 'sha256': digest(out/'matpes.xyz'),
    }
    (out/'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print(meta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, help='cache containing loup-f2-data/')
    cli.add_argument('output', type=Path)
    cli.add_argument('--parent-sites', type=int, default=192)
    args = cli.parse_args()
    if args.parent_sites <= 0 or args.output.exists():
        cli.error('need a positive site cap and a new output directory')
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp)/'train'
        staged.mkdir()
        balance(args.root, staged, args.parent_sites)
        staged.rename(args.output)


if __name__ == '__main__':
    main()
