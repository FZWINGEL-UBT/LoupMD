#!/usr/bin/env python3
"""Compare sealed K5 trajectories on fresh or prototype qualification panels.

Each panel has one frame per parent. From the nine (method, seed) checkpoints
in the headerless TSV lock (method, seed, path, SHA256), make D/METHOD-SEED/:
  loup_f_train --epochs 0 --load-ckpt CKPT --valid-head matpes=M --valid-head omat24=O > efs
  loup_f_forces CKPT HEAD FILE > HEAD.csv  # once per head
Then: python score_tail.py PANEL_DIR D LOCK.tsv DATA_DIR NEW_OUT --panel fresh
DATA_DIR holds the original, not augmented, matpes128k and omat24_128k folders.
All force statistics are component errors in meV/Å. Intervals describe parent
sampling conditional on the three fits, not uncertainty over training seeds.
"""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import re

from ase.data import atomic_numbers, chemical_symbols
from ase.io import iread
import numpy as np

from compare_forces import COLUMNS, properties, sha256, statistics


METHODS = ('joint', 'control', 'robust')
SEEDS = (42, 43, 44)
TRAIN = {'matpes': 'matpes128k/train131072.xyz', 'omat24': 'omat24_128k/train.xyz'}


def training_support(path):
    """Count each unordered co-occurrence once per frame, including unary support."""
    counts = np.zeros((len(chemical_symbols),) * 2, dtype=np.int64)
    with path.open() as f:
        while line := f.readline():
            next(f)
            species = {atomic_numbers[next(f).split(None, 1)[0]] for _ in range(int(line))}
            for i, j in product(species, repeat=2):
                counts[i, j] += 1
    return counts


def references(path, counts):
    parents, rows, support = set(), [], []
    for i, atoms in enumerate(iread(path, format='extxyz', properties_parser=properties)):
        parent = atoms.info['mp_id'] if 'mp_id' in atoms.info else atoms.info['sid'].split('_', 1)[0]
        if parent in parents:
            raise ValueError(f'{path}: duplicate parent {parent}')
        parents.add(parent)
        group = np.unique(atoms.numbers)
        support.extend(counts[atoms.numbers[:, None], group].min(axis=1))
        for j, (z, force) in enumerate(zip(atoms.numbers, atoms.get_forces(apply_constraint=False))):
            rows.append((i, j, z, *force))
    return np.array(rows), np.array(support)


def prediction(run, head, refs):
    log = (run / 'efs').read_text()
    pattern = (rf'Valid Head\[{head}\]: E=([\d.]+) meV/at +F=([\d.]+) meV/A '
               r'+S=([\d.]+) meV/A\^3 \(nE=(\d+)\)')
    scores = set(re.findall(pattern, log))
    if 'EVAL OVERALL: PASS' not in log or len(scores) != 1:
        raise ValueError(f'{run}: missing or ambiguous {head} evaluation')
    e, f, s, n = scores.pop()
    path = run / f'{head}.csv'
    with path.open() as stream:
        if next(stream).strip() != '# zbl=2' or next(stream).strip() != COLUMNS:
            raise ValueError(f'{path}: expected shifted-core force CSV')
        values = np.loadtxt(stream, delimiter=',', ndmin=2)
    if (values.shape != (len(refs), 9) or not np.isfinite(values).all()
            or not np.array_equal(values[:, :6], refs) or int(n) != refs[-1, 0] + 1):
        raise ValueError(f'{path}: incomplete or misaligned force dump')
    err = values[:, 6:] - refs[:, 3:]
    stats = statistics(refs[:, 3:], err)
    if abs(stats['RMSE_meV_A'] - float(f)) > .006:
        raise ValueError(f'{path}: native and reconstructed force RMSE disagree')
    return dict(E_meV_atom=e, S_meV_A3=s, F_rmse=stats['RMSE_meV_A'], F_mae=stats['MAE_meV_A'],
                F_p99=stats['p99_meV_A'], F_signed=stats['signed_mean_meV_A'],
                F_signbias=stats['signed_along_ref_sign_meV_A'], force_dump_sha256=sha256(path)), (1000 * err) ** 2


def contrasts(frame, losses, mask):
    """Resample the same nonempty parents for all methods/seeds, then pool 3N errors."""
    _, ids, counts = np.unique(frame[mask], return_inverse=True, return_counts=True)
    # Average squared errors across fits, never average predictions or count seeds as new data.
    sums = np.column_stack([np.bincount(ids, weights=loss[mask]) for loss in losses])
    point = np.sqrt(sums.sum(axis=0) / counts.sum())
    bounds = [('', '')] * (len(METHODS) - 1)
    if len(counts) >= 10:
        rng = np.random.default_rng(20261216)
        boot = np.empty((10000, len(METHODS)))
        offsets = len(counts) * np.arange(100)[:, None]
        for start in range(0, len(boot), 100):
            draws = rng.integers(len(counts), size=(100, len(counts)))
            draws += offsets
            weights = np.bincount(draws.ravel(), minlength=draws.size).reshape(100, -1).astype(float)
            boot[start:start + 100] = np.sqrt((weights @ sums) / (weights @ counts)[:, None])
        bounds = np.percentile(boot[:, -1:] - boot[:, :-1], [2.5, 97.5], axis=0).T
    for i, method in enumerate(METHODS[:-1]):
        lo, hi = bounds[i]
        yield dict(baseline=method, parents=len(counts), atoms=counts.sum(), baseline_rmse=point[i],
                   robust_rmse=point[-1], delta=point[-1] - point[i], lower95=lo, upper95=hi,
                   parents_improved=int(np.sum(sums[:, -1] < sums[:, i])))


def evaluate(args, head, manifest, checkpoints):
    path = args.panel_dir / f'{head}_{args.panel}.xyz'
    train = args.data / TRAIN[head]
    digest = sha256(path)
    if digest != manifest['outputs'][path.name] or sha256(train) != manifest['inputs'][train.name]:
        raise ValueError(f'{head}: changed train or panel')
    refs, support = references(path, training_support(train))
    frame, z = refs[:, 0].astype(int), refs[:, 2].astype(int)
    sizes = np.bincount(frame)
    norm = np.linalg.norm(refs[:, 3:], axis=1)
    masks = {'all': norm >= 0, 'rare': support < 100, 'high': norm >= 5, 'rare_high': (support < 100) & (norm >= 5),
             'low': norm < .5, 'through50': norm <= 50}
    frame_peak = np.maximum.reduceat(norm, np.r_[0, sizes.cumsum()[:-1]])
    masks['frame_max50'] = frame_peak[frame] <= 50
    if args.panel == 'prototype':
        records = args.panel_dir / 'records.csv'
        if sha256(records) != manifest['outputs'][records.name]:
            raise ValueError('Changed prototype metadata')
        with records.open() as f:
            rows = [r for r in csv.DictReader(f) if r['corpus'] == head]
        if len(rows) != len(sizes) or any(int(r['frame']) != i or int(r['atoms']) != sizes[i]
                                          for i, r in enumerate(rows)):
            raise ValueError('Misaligned prototype metadata')
        masks['small'] = sizes[frame] <= 32
        masks['strict'] = np.array([r['strict'] == '1' for r in rows])[frame]
    unique = np.unique(np.column_stack((frame, z)), axis=0)
    pop = np.bincount(unique[:, 1])
    count = np.bincount(z)
    eligible = np.flatnonzero(pop >= 10)
    summary, elements, paired, losses = [], [], [], []
    for method in METHODS:
        total = np.zeros(len(frame))
        for seed in SEEDS:
            run = args.predictions / f'{method}-{seed}'
            stats, square = prediction(run, head, refs)
            loss = square.mean(axis=1)
            total += loss
            row = dict(head=head, method=method, seed=seed, frames=len(sizes), atoms=len(frame), **stats,
                       xyz_sha256=digest, ema_sha256=checkpoints[method, seed])
            for name, mask in masks.items():
                if name != 'all':
                    row[name + '_atoms'] = mask.sum()
                    row[name + '_rmse'] = np.sqrt(loss[mask].mean()) if mask.any() else ''
            by_z = np.sqrt(np.bincount(z, weights=loss)[eligible] / count[eligible])
            if len(eligible):
                worst = eligible[by_z.argmax()]
                row.update(elements_ge10=len(eligible), macro_rmse=by_z.mean(), worst=chemical_symbols[worst],
                           worst_frames=pop[worst], worst_rmse=by_z.max())
            summary.append(row)
        losses.append(total / len(SEEDS))
    for k in np.flatnonzero(count):
        elements.append(dict(head=head, element=chemical_symbols[k], parents=pop[k], atoms=count[k],
                             **{m: np.sqrt(x[z == k].mean()) for m, x in zip(METHODS, losses)}))
    for name, mask in masks.items():
        if mask.any():
            paired.extend(dict(head=head, subset=name, **row) for row in contrasts(frame, losses, mask))
    return summary, elements, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('panel_dir', 'predictions', 'lock', 'data', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--panel', required=True, choices=('fresh', 'prototype'))
    args = parser.parse_args()
    manifest = json.loads((args.panel_dir / 'manifest.json').read_text())
    checkpoints = {}
    with args.lock.open() as f:
        for method, seed, path, digest in csv.reader(f, delimiter='\t'):
            key = method, int(seed)
            if key in checkpoints or sha256(Path(path)) != digest:
                raise ValueError(f'{key}: repeated or changed checkpoint')
            checkpoints[key] = digest
    if checkpoints.keys() != set(product(METHODS, SEEDS)):
        raise ValueError('Expected the nine locked fits')
    tables = [evaluate(args, head, manifest, checkpoints) for head in TRAIN]
    args.out.mkdir()
    for suffix, groups in zip(('', '_elements', '_paired'), zip(*tables)):
        keys = dict.fromkeys(k for group in groups for row in group for k in row)
        with (args.out / f'qualification_{args.panel}{suffix}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
            writer.writeheader()
            for group in groups:
                for row in group:
                    writer.writerow({k: f'{v:.9g}' if isinstance(v, float) else v for k, v in row.items()})


if __name__ == '__main__':
    main()
