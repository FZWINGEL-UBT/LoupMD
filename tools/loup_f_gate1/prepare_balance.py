#!/usr/bin/env python3
"""Append the balance donors to prepare_message.py TRAIN and replay evaluation.

  python prepare_balance.py --omat24 MESSAGE/train/omat24.xyz --raw-dir RAW \
      --train-raw-dir TRAIN --outdir FRESH

Use the PBE train/validation parquet and corrected validation ASE cache from
prepare_message.py, with the same Python/NumPy environment for wrapping.
See docs/loup_f/balance_shards.csv for exact TRAIN member -> file names and
uncompressed SHA-256. Alternatively put the full 241018 TRAIN archives in a
directory as {300,500,1000}.tar.gz and pass --train-archives instead.
Donor slots are absolute; LMDB keys are literal, parquet offsets and atom
indices zero-based. Only train/ is for fitting. MatPES TRAIN is unchanged.
blind/ includes MatPES low_force: new geometries, NOT unseen compositions.
The retired message panel is not replayed. No upstream test split is used.

Kaplan et al., MatPES, https://arxiv.org/abs/2503.04070 (PBE v2025.3).
Barroso-Luque et al., OMat24, https://arxiv.org/abs/2410.12771 §§2.2, 2.4
(rattled-subsample TRAIN, corrected 241220 validation). The assignments,
strata and weights are Loup-F choices.
"""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_context import ROOT, parquet_frames
from prepare_frontier import PARQUET, require_hash
from prepare_message import DIGESTS as MESSAGE, ase_frames, manifest as previous, unpack

TRAIN = 'train/omat24.xyz'
MANIFESTS = {
    'shards': '57648d3fc0761bb08d13b7e455513f5306b9fbdb3b71cf3cd77c68da497fb2a8',
    'donors': '1578ed9ff156a6161c0235af8501cae1ecd36162e842042e3c5a528e2df1deae',
    'blind': '40e93671f97f61bb541aba8fe450a8eb773d4c9d1a1786b5a18eb0725c71ef32',
}
DIGESTS = {
    'train/omat24.xyz': '15cb6f5f38af07e543eb96b07588c220631911997a0aeacf61eef9a7ec760b38',
    'blind/matpes.xyz': '6d0c724f2458011fa84b7e99c1c0fe3ed88715d81fc95776b945960db36fe899',
    'blind/omat24.xyz': '8713e49a73f4fbfa7c366d84e25f5eedaf4ee2e7212971a6e98705505b42c90d',
}


def manifest(name):
    path = ROOT / f'docs/loup_f/balance_{name}.csv'
    # Pin weights, strata and site masks as well as coordinates, allowing
    # checkout newline conversion as in prepare_message.py.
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
    wanted.update({f'{split}.parquet': {} for split in PARQUET})
    frames = {name: [] for name in DIGESTS}
    seen = {key: set() for key in ('uid', 'parent', 'reduced_formula')}
    for name in ('donors', 'blind'):
        for row in previous(name):
            for field, values in seen.items():
                values.add(row[field])
    for name in ('donors', 'blind'):
        for row in manifest(name):
            if name == 'donors':
                target = TRAIN
                source, key = row['shard'], row['key']
                index = int(row['slot']) - 135168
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
            wanted[source][key] = row, target, index
            frames[target].append(None)
    return wanted, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--omat24', type=Path, required=True, help='135168-frame message TRAIN prefix')
    parser.add_argument('--raw-dir', type=Path, required=True, help='PBE parquet and OMat24 ASE cache')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--train-raw-dir', type=Path, help='separate cache of TRAIN shards')
    sources.add_argument('--train-archives', type=Path, help='directory of TRAIN tar.gz files')
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.exists() or args.outdir.resolve().is_relative_to(ROOT):
        parser.error('Choose a fresh output directory outside the repository')
    shards = {row['shard']: row for row in manifest('shards')}
    wanted, frames = assignments(shards)
    require_hash(args.omat24, MESSAGE[TRAIN])
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.outdir.parent) as tmp:
        train_raw = args.train_raw_dir or args.raw_dir
        if args.train_archives:
            train_raw = Path(tmp)
            unpack(args.train_archives, shards, train_raw)
        parquet_frames(args.raw_dir, wanted, frames)
        ase_frames(args.raw_dir, train_raw, shards, wanted, frames)
        out = Path(tmp) / 'balance'
        for name, rows in frames.items():
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('wb') as dst:
                if name == TRAIN:
                    with args.omat24.open('rb') as src:
                        shutil.copyfileobj(src, dst, 1 << 20)
                dst.writelines(rows)
            require_hash(path, DIGESTS[name])
            print(name, DIGESTS[name], 'appended' if name == TRAIN else 'held out', len(rows))
        out.rename(args.outdir)


if __name__ == '__main__':
    main()
