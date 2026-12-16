#!/usr/bin/env python3
"""Rebuild the TRAIN-only MatPES hard-geometry continuation from its frozen assignments.

Use the unchanged train131072.xyz and v2025.3 PBE train.parquet, not an eval set.
Kaplan et al., MatPES, https://arxiv.org/abs/2503.04070. Donor selection and
loss weighting are Loup-F choices; use the resulting train.xyz instead of, not
in addition to, train131072.xyz. See docs/loup_f/PRETRAINING_LONG.md.
"""

import argparse
import csv
import math
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_scale_data as matpes
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
TRAIN_SHA = '4611e13b279f514f307fc66ab2dd81994e472aac4480a9a50c31c2f159b1dc83'
PARQUET_SHA = '91b2c484f3b5bb21701a9d0ffc7015bd622e80640a5ce54c7864f5b67d3685ac'
RESULT_SHA = '25d194fce6382454c00facdcc5c27acf528f3895b9ee82febec54bb4f2ed7c65'


def donors(path):
    with (ROOT / 'docs/loup_f/overlap_donors.csv').open() as f:
        wanted = {int(r['source_zero_based'].split(':')[1]): r for r in csv.DictReader(f)}
    # Only materialize the selected rows, never the entire parquet as Python objects.
    start = 0
    replacements = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=matpes.COLS):
        indices = [i - start for i in wanted if start <= i < start + batch.num_rows]
        if indices:
            for i, r in zip(indices, batch.take(indices).to_pylist(), strict=True):
                pin = wanted.pop(start + i)
                peak = max(math.hypot(*v) for v in r['forces'])
                if (r['matpes_id'] != pin['new_uid'] or r['mp_id'] != pin['parent'] or
                        r['functional'] != 'PBE' or not 8 <= peak <= 150 or peak <= float(pin['old_peak'])):
                    raise ValueError(f'Invalid TRAIN sibling at row {start+i}')
                r['positions'] = matpes.wrap_positions(r['positions'], r['lattice']).tolist()
                text = matpes.row_to_extxyz(r, 'train')
                weight = min(1., (35 / peak)**1.5)
                text = text.replace('pbc="T T T"\n', f'pbc="T T T" weight={weight:.9g}\n')
                replacements[int(pin['frame_zero_based'])] = text.encode()
        start += batch.num_rows
    if wanted or len(replacements) != 309:
        raise ValueError('Incomplete training assignment')
    return replacements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    if args.outdir.resolve().is_relative_to(ROOT) or args.outdir.exists():
        parser.error('Choose a fresh output directory outside the repository')
    raw = args.raw_dir / 'train.parquet'
    if matpes.sha256_file(args.train) != TRAIN_SHA or matpes.sha256_file(raw) != PARQUET_SHA:
        parser.error('Expected original MatPES train131072.xyz and PBE train.parquet')
    swaps = donors(raw)
    args.outdir.mkdir(parents=True)
    with TemporaryDirectory(dir=args.outdir) as tmp:
        result = Path(tmp) / 'train.xyz'
        with args.train.open('rb') as src, result.open('wb') as dst:
            for i, count in enumerate(src):
                n = int(count) + 1
                if i in swaps:
                    dst.write(swaps[i])
                    for _ in range(n):
                        next(src)
                else:
                    dst.write(count)
                    dst.writelines(islice(src, n))
        if matpes.sha256_file(result) != RESULT_SHA:
            raise ValueError('Replayed bytes differ from the qualified training split')
        result.rename(args.outdir / 'train.xyz')
    print(args.outdir / 'train.xyz', RESULT_SHA, 'replaced', len(swaps))


if __name__ == '__main__':
    main()
