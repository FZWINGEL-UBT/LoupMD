#!/usr/bin/env python3
"""Extract OMat24 training parent labels offline from the pinned 128k caches.

Python >=3.10, NumPy, ASE, LMDB. Repeat --raw-dir for the 4k/32k/128k
caches retained by prepare_omat24.py. No geometry, energy, force or stress
is exported. Barroso-Luque et al., https://arxiv.org/abs/2410.12771 §§2.2,
2.4 (CC BY 4.0); 241018 rattled training subsamples.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import zlib

import lmdb

import prepare_omat24 as omat


def extract(args):
    groups = defaultdict(list)
    selected = json.loads(args.provenance.read_text())['splits']['train']['selected']
    for r in selected:
        groups[r['shard']].append((r['key'], r['sid']))
    labels = {}
    for temp in (300, 500, 1000):
        shards = omat.SHARDS['train', temp] | omat.EXTRA_SHARDS[temp] | omat.LARGE_SHARDS[temp]
        for i, expected in enumerate(shards.values(), 1):
            suffix = '' if i == 1 else f'-{i}'
            name = f'train-{temp}{suffix}.aselmdb'
            if name not in groups:
                continue
            path = next((p / name for p in args.raw_dir if (p / name).is_file()), None)
            if not path or omat.sha256(path) != expected:
                raise ValueError(f'Missing or changed OMat24 database {name}')
            with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as db, db.begin() as txn:
                for key, sid in groups.pop(name):
                    data = json.loads(zlib.decompress(txn.get(str(key).encode())))['data']
                    if data['sid'] != sid or not sid.startswith(data['parent_id'] + '_'):
                        raise ValueError(f'Provenance mismatch in {name}:{key}')
                    labels[sid] = data['parent_prototype_label']
    if groups or len(labels) != len(selected) or len(labels) != 131072:
        raise ValueError('Incomplete training parent census')
    with args.output.open('x', encoding='ascii', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['sid', 'parent_prototype_label'])
        writer.writerows(sorted(labels.items()))
    print(omat.sha256(args.output), args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error('Write the parent map outside the repository')
    extract(args)
