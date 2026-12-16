#!/usr/bin/env python3
"""Rebuild only the independent 120-epoch evaluation sets, never TRAIN.

Use the same raw validation LMDBs, PBE parquet and wrapping environment as
prepare_balance.py. OMat24 formulas are unseen; MatPES geometries are new
but their compositions are not. No upstream test splits are used.

Kaplan et al., MatPES, https://arxiv.org/abs/2503.04070 (PBE v2025.3).
Barroso-Luque et al., OMat24, https://arxiv.org/abs/2410.12771 §§2.2, 2.4
(corrected 241220 rattled-subsample validation). Strata are Loup-F choices.
"""

import argparse
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_balance import manifest
from prepare_context import ROOT, parquet_frames
from prepare_frontier import PARQUET, require_hash
from prepare_message import ase_frames

PANEL = ROOT / 'docs/loup_f/long120_blind.csv'
PANEL_SHA256 = '3bf39f1c94b7cb92b627a7ea68843e284f9a0293f49b9a3c69fec185833ea9c9'
DIGESTS = {
    'matpes': 'a9836b2ecc0f90019db4361ee67f578c517cc571d189f8f483b297d6500ec54b',
    'omat24': '5690975efd01c58038a437991269d22a8775be46dbe521e1e342fbd6d7291ba8',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.exists() or args.outdir.resolve().is_relative_to(ROOT):
        parser.error('Choose a fresh output directory outside the repository')
    shards = {r['shard']: r for r in manifest('shards') if r['split'] == 'val'}
    wanted = {name: {} for name in shards}
    wanted.update({f'{split}.parquet': {} for split in PARQUET})
    frames = {head: [] for head in DIGESTS}
    # Pin the split and atomic masks too; allow newline conversion on checkout.
    with PANEL.open(encoding='utf-8') as stream:
        h = hashlib.sha256()
        for line in stream:
            h.update(line.encode())
        if h.hexdigest() != PANEL_SHA256:
            raise ValueError(f'Changed panel: {PANEL}')
        stream.seek(0)
        for row in csv.DictReader(stream):
            name, key = row['source_zero_based'].split(':')
            head, index = row['head'], int(row['frame'])
            if index != len(frames[head]) or key in wanted[name]:
                raise ValueError(f'Invalid assignment at {name}:{key}')
            wanted[name][key] = row, head, index
            frames[head].append(None)
    parquet_frames(args.raw_dir, wanted, frames)
    ase_frames(args.raw_dir, args.raw_dir, shards, wanted, frames)
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.outdir.parent) as tmp:
        out = Path(tmp) / 'blind'
        out.mkdir()
        for head, rows in frames.items():
            path = out / f'{head}.xyz'
            with path.open('wb') as stream:
                stream.writelines(rows)
            require_hash(path, DIGESTS[head])
            print(path.name, DIGESTS[head], 'held out', len(rows))
        out.rename(args.outdir)


if __name__ == '__main__':
    main()
