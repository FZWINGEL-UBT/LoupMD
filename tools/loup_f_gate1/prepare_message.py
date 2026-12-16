#!/usr/bin/env python3
"""Replay the message-passing screen from the robust OMat24 prefix and DFT data.

Use train.xyz from prepare_tail.py --recipe robust, NOT the context append.
MatPES training is unchanged. Never train or validate on blind/. Example:
  python prepare_message.py --omat24 ROBUST/train.xyz --raw-dir RAW \\
      --train-archives PREFIXES --outdir FRESH
For byte reproduction use Python 3.10, numpy 2.2.6, ase 3.27.0, pyarrow 25.0.1
and lmdb 3.0.0 (coordinate wrapping depends on floating point arithmetic).

See docs/loup_f/message_shards.csv for URLs and tar member -> shard names.
SHA-256 covers the complete uncompressed files. Use the same PBE parquet and
validation ASE cache as prepare_context.py. Either supply the additional
TRAIN shards there or via --train-raw-dir, or save bytes 0-1299999999
(inclusive) of each listed TRAIN archive as {300,500,1000}.tar.gz in
--train-archives. The latter needs no extraction step. Ordinals count ASE
members starting at one; the empty 500 K ordinal 45 is not a source.
The CSV split is upstream: both PBE sources contribute only to blind/.
Donor rare_pair_high_codes are semicolon-separated 100*min(Z)+max(Z).
Both manifests use zero-based, space-separated high_indices.

Kaplan et al., MatPES, https://arxiv.org/abs/2503.04070 (PBE v2025.3).
Barroso-Luque et al., OMat24, https://arxiv.org/abs/2410.12771 §§2.2, 2.4
(241018 rattled-subsample TRAIN, corrected 241220 validation). The panel,
assignments and weights are Loup-F choices, not published test splits.
"""

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import zlib
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np

from prepare_context import OMA_PREFIX, ROOT, parquet_frames
from prepare_frontier import require_hash
from prepare_tail import serialize

MANIFESTS = {
    'shards': '8679f4e7f4718fbd809b62b7ad52c0e2dfab391c4160fb82ee60f7403c0fa632',
    'donors': 'e02fde8620bf511456ac53e31217ab3ae26fe6efefe8fb03f0a21cbc54e9b454',
    'blind': '28483d564331876a53cf7abb50c12fe0c2d06e6cb903d0080cb771ab5948c5ae',
}
DIGESTS = {
    'train/omat24.xyz': 'f12a5724952ea53ad53ef84774ed77114f5cecacaf0b979ff55c679d209c852d',
    'blind/matpes.xyz': '586f64cd9c2dad1dcf11d329700d99c115e9176eeee3e6d6ebb4c9b6d04fa92a',
    'blind/omat24.xyz': 'e77cfd5d9079126ea73a34acc3d5eed4ad76787f94ef6d11ed9e85ce36eed800',
}


def manifest(name):
    path = ROOT / f'docs/loup_f/message_{name}.csv'
    # Ignore checkout line-ending conversion, but pin even the non-XYZ
    # fields (family assignments, strata and contact indices).
    with path.open(encoding='utf-8') as src:
        h = hashlib.sha256()
        for line in src:
            h.update(line.encode())
        if h.hexdigest() != MANIFESTS[name]:
            raise ValueError(f'Changed manifest: {path}')
        src.seek(0)
        yield from csv.DictReader(src)


def assignments(shards):
    wanted = {name: {} for name in shards}
    frames = {name: [] for name in DIGESTS}
    seen = {key: set() for key in ('uid', 'parent', 'reduced_formula')}
    for name in ('donors', 'blind'):
        for row in manifest(name):
            if name == 'donors':
                target = 'train/omat24.xyz'
                source, key = row['shard'], row['key']
                index = int(row['slot']) - 131072
            else:
                target = f'blind/{row["head"]}.xyz'
                source, key = row['source_zero_based'].split(':')
                index = int(row['frame'])
            if index != len(frames[target]) or key in wanted[source]:
                raise ValueError(f'Invalid assignment at {source}:{key}')
            for field, values in seen.items():
                if row[field] in values:
                    raise ValueError(f'Repeated {field}: {row[field]}')
                values.add(row[field])
            # Parquet offsets are zero-based; LMDB keys are literal ASCII,
            # never ordinals into the database or sorted-key indices.
            wanted[source][key] = row, target, index
            frames[target].append(None)
    return wanted, frames


def unpack(archives, shards, dest):
    """Stream only requested regular files. Never extract paths from a tar."""
    groups = defaultdict(dict)
    for name, info in shards.items():
        if name.startswith('train-'):
            groups[info['sampling_K']][info['member']] = name
    for temp, members in groups.items():
        with tarfile.open(archives / f'{temp}.tar.gz', 'r|gz', bufsize=262144) as tar:
            for entry in tar:
                if entry.name not in members:
                    continue
                name = members.pop(entry.name)
                if not entry.isfile() or entry.issparse() or entry.size != int(shards[name]['bytes']):
                    raise ValueError(f'Invalid archive member: {entry.name}')
                with tar.extractfile(entry) as src, (dest / name).open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                if not members:
                    break  # Only the prefix through the last requested DB is needed.
        if members:
            raise ValueError(f'Missing archive members: {list(members)}')


def ase_frames(raw, train_raw, shards, wanted, frames):
    # prepare_context.ase_frames expects all 93 *previous* TRAIN shards.
    # The robust prefix is already frozen; only open this screen's sources.
    for name, rows in wanted.items():
        info = shards[name]
        train = info['split'] == 'train'
        path = (train_raw if train else raw) / name
        require_hash(path, info['sha256'])
        with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
            for key, (row, target, slot) in rows.items():
                blob = txn.get(key.encode('ascii'))
                if blob is None:
                    raise ValueError(f'Missing LMDB key: {name}:{key}')
                record = json.loads(zlib.decompress(blob))
                data = record['data']
                if (train != target.startswith('train/') or data['sid'] != row['uid'] or
                        data['parent_id'].split('_')[0] != row['parent'] or data['task_type'] != 'Static' or
                        data['calc_id'] != info['member'].split('/')[0] or not all(record['pbc'])):
                    raise ValueError(f'Wrong OMat24 record: {name}:{key}')
                header, atoms = serialize(record, np.asarray(record['cell']), np.asarray(record['positions']),
                                          record['forces'], np.asarray(record['stress']))
                tag = f'weight={row["weight"]}' if train else 'split=blind'
                frame = f'{len(record["numbers"])}\n{header} {tag}\n{atoms}'.encode()
                if train and hashlib.sha256(frame).hexdigest() != row['frame_sha256']:
                    raise ValueError(f'Wrong donor bytes at {name}:{key}; check wrapping environment')
                frames[target][slot] = frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--omat24', type=Path, required=True, help='robust 131072-frame TRAIN prefix')
    parser.add_argument('--raw-dir', type=Path, required=True, help='PBE parquet and OMat24 ASE cache')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--train-raw-dir', type=Path, help='separate cache of new TRAIN shards')
    sources.add_argument('--train-archives', type=Path, help='directory of TRAIN tar.gz prefixes')
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.exists() or args.outdir.resolve().is_relative_to(ROOT):
        parser.error('Choose a fresh output directory outside the repository')
    shards = {row['shard']: row for row in manifest('shards')}
    wanted, frames = assignments(shards)
    require_hash(args.omat24, OMA_PREFIX)
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.outdir.parent) as tmp:
        train_raw = args.train_raw_dir or args.raw_dir
        if args.train_archives:
            train_raw = Path(tmp)
            unpack(args.train_archives, shards, train_raw)
        parquet_frames(args.raw_dir, wanted, frames)
        ase_frames(args.raw_dir, train_raw, shards, wanted, frames)
        out = Path(tmp) / 'message'
        for name, rows in frames.items():
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as dst:
                if name.startswith('train/'):
                    with args.omat24.open('rb') as src:
                        shutil.copyfileobj(src, dst, 1 << 20)
                dst.writelines(rows)
            require_hash(path, DIGESTS[name])
            print(name, DIGESTS[name], 'appended' if name.startswith('train/') else 'held out', len(rows))
        out.rename(args.outdir)


if __name__ == '__main__':
    main()
