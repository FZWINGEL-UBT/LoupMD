#!/usr/bin/env python3
"""Rebuild the append-only context experiment from pinned PBE / ASE sources.

MatPES (Kaplan et al., https://arxiv.org/abs/2503.04070) and OMat24
(Barroso-Luque et al., https://arxiv.org/abs/2410.12771). Assignments,
weights and evaluation strata are Loup-F choices, not the papers' splits.
Use only train/ for fitting. blind/ is a retired diagnostic, not validation.
"""

import argparse
import csv
import json
import shutil
import zlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np
import pyarrow.parquet as pq

import prepare_omat24 as omat
import prepare_scale_data as matpes
from prepare_frontier import PARQUET, require_hash
from prepare_matpes_contacts import RESULT_SHA as MAT_PREFIX
from prepare_tail import serialize, training_shards

ROOT = Path(__file__).resolve().parents[2]
OMA_PREFIX = '49d82254bcd6e707a157ff24fffbc334a7dace63df724f1727ad584efbaa2cb5'
DIGESTS = {
    'train/matpes.xyz': '0cc843db7bd33c2010ecd699a9287272b77221f4e22baf9c0d4c7839d1a6b38b',
    'train/omat24.xyz': 'b156c4016320389dc401c822efaa5cfedb40215e30327683fbc602f1ade22352',
    'blind/matpes.xyz': '858f9ce76f3743bcda7fc1f3254909666c0d2c1a53be154b8eafeebc152dca2e',
    'blind/omat24.xyz': '308bacd63a199557d42214cc0e0670ee2368590f31b3d346ac0417ea1656fe3d',
}


def assignments():
    # A parquet offset is zero-based. An LMDB key is the literal ASCII key,
    # *not* an offset into sorted keys. Neither depends on traversal order.
    wanted = defaultdict(dict)
    frames = {name: [] for name in DIGESTS}
    seen = {key: set() for key in ('uid', 'parent', 'reduced_formula')}
    for name in ('matpes', 'omat24', 'blind'):
        with (ROOT / f'docs/loup_f/context_{name}.csv').open() as f:
            for row in csv.DictReader(f):
                if name == 'blind':
                    for key, values in seen.items():
                        if row[key] in values:
                            raise ValueError(f'Blind overlap: {key}={row[key]}')
                    path = f'blind/{row["head"]}.xyz'
                else:
                    path = f'train/{name}.xyz'
                for key, values in seen.items():
                    values.add(row[key])
                if name == 'omat24':
                    source, key = row['shard'], row['key']
                else:
                    source, key = row['source_zero_based'].split(':')
                if key in wanted[source]:
                    raise ValueError(f'Repeated source: {source}:{key}')
                wanted[source][key] = row, path, len(frames[path])
                frames[path].append(None)
    return wanted, frames


def parquet_frames(raw, wanted, frames):
    for split, digest in PARQUET.items():
        path = raw / f'{split}.parquet'
        require_hash(path, digest)
        rows = wanted.pop(path.name)
        offsets = iter(sorted(map(int, rows)))
        index = next(offsets, None)
        start = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=matpes.COLS):
            selected = []
            while index is not None and index < start + batch.num_rows:
                selected.append(index - start)
                index = next(offsets, None)
            if selected:
                for i, record in zip(selected, batch.take(selected).to_pylist(), strict=True):
                    row, target, slot = rows[str(start + i)]
                    train = target.startswith('train/')
                    if (record['matpes_id'] != row['uid'] or record['mp_id'] != row['parent'] or
                            record['functional'] != 'PBE' or train and split != 'train'):
                        raise ValueError(f'Wrong MatPES record: {path.name}:{start+i}')
                    record['positions'] = matpes.wrap_positions(record['positions'], record['lattice'])
                    text = matpes.row_to_extxyz(record, 'train' if train else 'blind')
                    if train:
                        text = text.replace('pbc="T T T"\n', f'pbc="T T T" weight={row["weight"]}\n')
                    frames[target][slot] = text.encode()
            if index is None:
                break
            start += batch.num_rows


def ase_frames(raw, wanted, frames):
    shards = {path.name: path for path in training_shards([raw], full=True)}
    for temp in (300, 500, 1000):
        path = raw / f'val-{temp}.aselmdb'
        require_hash(path, omat.SHARDS['val', temp]['data'])
        shards[path.name] = path
    for name, rows in wanted.items():
        with lmdb.open(str(shards[name]), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
            for key, (row, target, slot) in rows.items():
                record = json.loads(zlib.decompress(txn.get(key.encode('ascii'))))
                data = record['data']
                train = target.startswith('train/')
                if (train != name.startswith('train-') or data['sid'] != row['uid'] or
                        data['parent_id'].split('_')[0] != row['parent'] or data['task_type'] != 'Static' or
                        not all(record['pbc'])):
                    raise ValueError(f'Wrong OMat24 record: {name}:{key}')
                header, atoms = serialize(record, np.asarray(record['cell']), np.asarray(record['positions']),
                                          record['forces'], np.asarray(record['stress']))
                tag = f'weight={row["weight"]}' if train else 'split=blind'
                frames[target][slot] = f'{len(record["numbers"])}\n{header} {tag}\n{atoms}'.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matpes', type=Path, required=True, help='MatPES TRAIN after contact substitutions')
    parser.add_argument('--omat24', type=Path, required=True, help='robust.xyz, NOT the contact substitutions')
    parser.add_argument('--raw-dir', type=Path, required=True, help='PBE train/validation parquet and TRAIN/val ASE shards')
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.exists() or args.outdir.resolve().is_relative_to(ROOT):
        parser.error('Choose a fresh output directory outside the repository')
    require_hash(args.matpes, MAT_PREFIX)
    require_hash(args.omat24, OMA_PREFIX)
    wanted, frames = assignments()
    parquet_frames(args.raw_dir, wanted, frames)
    ase_frames(args.raw_dir, wanted, frames)
    prefixes = {'train/matpes.xyz': args.matpes, 'train/omat24.xyz': args.omat24}
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.outdir.parent) as tmp:
        out = Path(tmp) / 'context'
        for name, rows in frames.items():
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as dst:
                if name in prefixes:
                    with prefixes[name].open('rb') as src:
                        shutil.copyfileobj(src, dst, 1 << 20)
                dst.writelines(rows)
            require_hash(path, DIGESTS[name])
            print(name, DIGESTS[name], 'appended' if name in prefixes else 'held out', len(rows))
        out.rename(args.outdir)


if __name__ == '__main__':
    main()
