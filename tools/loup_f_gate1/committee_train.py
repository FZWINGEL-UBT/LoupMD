#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Select fresh DFT slots from the unused part of the OMat trajectory arm.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771, CC BY 4.0.
Candidates are new relative to the 2,019,167-frame random-prefix recipe,
not to historical stratification experiments. Never append to the latter.
Use native loup_f_forces on pool.xyz before selecting. No refitting or
replacement of DFT labels; UID/geometry and original serialized bytes persist.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers

from acquisition_probe import rankers
from phonondb_pairs import BASE, boundary, digest, shape
from pressure_dev import EXTRA, require_file
from pressure_train import VETO


SEEDS = (42, 43, 44)
PINS = ('9f7c0675ff956bf56f84214697c9d036a216799550e10dad9465008f9e9b3519',
        '67f28397c14092fc61076e49216b080f5826ec61165f3a5af112c8b03f2fca0c',
        '8a92b28e13a3e30e93bf659632a458b930e6b9fe07167cf9356e10141a124cdc')


def records(path):
    with path.open(newline='') as f:
        yield from csv.DictReader(f)


def prepare(root, folder):
    _, parents, forms, shapes = boundary(root)
    sources = json.loads((root/BASE/'manifest.json').read_text())['inputs']
    candidate = sources.pop('stratified')
    # Limit the index to the candidates rather than retaining two million
    # frames of metadata. The parent veto also blocks whole trajectories.
    raw = require_file(root/candidate['csv']['path'], candidate['csv']['sha256'])
    rows = list(records(raw))
    pos = {r['parent']: i for i, r in enumerate(rows)}
    formula = {r['reduced_formula']: i for i, r in enumerate(rows)}
    xyz = {r['raw_mic_sha256']: i for i, r in enumerate(rows)}
    if len(rows) != 65536 or any(len(m) != len(rows) for m in (pos, formula, xyz)):
        raise ValueError('incomplete or non-independent trajectory archive')
    blocked = set()
    files = {s['csv']['path']: s['csv']['sha256'] for s in sources.values()}
    for key, pin in (files | EXTRA).items():
        for r in records(require_file(root/key, pin)):
            if r.get('parent') in pos:
                blocked.add(pos[r['parent']])
            if r['reduced_formula'] in formula:
                blocked.add(formula[r['reduced_formula']])
            if r.get('raw_mic_sha256') in xyz:
                blocked.add(xyz[r['raw_mic_sha256']])
    stems = {r['prototype_stem'] for r in records(root/'loup-f2-data/independent/locked/records.csv')
             if r['tier'] != 'seen'}
    for r in records(require_file(root/'loup-f2-data/pressure-hull/veto.csv', VETO)):
        parents.add(r['parent'])
        forms.add(r['formula'])
    source = require_file(root/candidate['xyz']['path'], candidate['xyz']['sha256'])
    folder.mkdir()
    with source.open('rb') as f, (folder/'pool.xyz').open('xb') as dest, (folder/'pool.csv').open('x') as out:
        names = 'frame shard key uid parent reduced_formula family trajectory sites frame_sha256'.split()
        writer = csv.DictWriter(out, fieldnames=names, lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        for i, r in enumerate(rows):
            line = next(f)
            if int(line) != int(r['sites']) or int(r['frame']) != i:
                raise ValueError('frame/ledger order mismatch')
            data = line + b''.join(next(f) for _ in range(int(line)+1))
            if hashlib.sha256(data).hexdigest() != r['frame_sha256']:
                raise ValueError('wrong frame digest')
            if (i in blocked or r['parent'] in parents or r['reduced_formula'] in forms
                    or r['family'].split(':')[0] in stems or shape(r['reduced_formula']) in shapes):
                continue
            writer.writerow(r)
            dest.write(data)
        if f.read(1):
            raise ValueError('extra frames')
    print('eligible', sum(1 for _ in records(folder/'pool.csv')))
    for name in ('pool.csv', 'pool.xyz'):
        print(digest(folder/name), name)


def read_forces(path, frame, local, z, ref, prediction):
    with path.open() as f:
        if next(f).strip() != '# zbl=2' or next(f).strip() != 'frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz':
            raise ValueError(f'wrong native output: {path}')
        data = np.loadtxt(f, delimiter=',')
    if (data.shape != (len(z), 9) or not np.isfinite(data).all() or not np.array_equal(data[:, 0], frame)
            or not np.array_equal(data[:, 1], local)
            or not np.array_equal(data[:, 2], z) or not np.array_equal(data[:, 3:6], ref)):
        raise ValueError(f'prediction order or reference mismatch: {path}')
    prediction[:] = data[:, 6:]


def select(folder, predictions, out, budget):
    rows = list(records(folder/'pool.csv'))
    sizes = np.array([int(r['sites']) for r in rows])
    if not 0 < budget < len(rows):
        raise ValueError('budget must be smaller than the available pool')
    starts = np.cumsum(sizes)-sizes
    z = np.empty(int(sizes.sum()), dtype=int)
    ref = np.empty((len(z), 3))
    offsets = []
    with (folder/'pool.xyz').open('rb') as f:
        for start, n in zip(starts, sizes, strict=True):
            offsets.append(f.tell())
            if int(next(f)) != n:
                raise ValueError('geometry size mismatch')
            next(f)
            for i in range(start, start+n):
                fields = next(f).split()
                z[i] = atomic_numbers[fields[0].decode()]
                ref[i] = fields[4:7]
        offsets.append(f.tell())
        if f.read(1):
            raise ValueError('extra candidate')
    pool_digest = digest(folder/'pool.xyz')
    frame = np.repeat(np.arange(len(sizes)), sizes)
    local = np.arange(len(z))-starts[frame]
    forces = np.empty((len(SEEDS), len(z), 3))
    hashes = []
    for seed, pin, pred in zip(SEEDS, PINS, forces, strict=True):
        file = predictions/f'{seed}.csv'
        hashes.append(digest(file))
        if (predictions/f'{seed}.sha256').read_text().split() != [pin, hashes[-1], pool_digest]:
            raise ValueError('wrong checkpoint or unpaired predictions')
        read_forces(file, frame, local, z, ref, pred)
    peak, scores = rankers(sizes, starts, forces, {})
    # Random slots first. Match exact source and number of atoms at every
    # index; all arms therefore preserve batching and the replay schedule.
    rng = np.random.default_rng(20261217)
    order = rng.permutation(len(rows))
    def key(i):
        return rows[i]['shard'], sizes[i]
    def matched(values):
        groups = defaultdict(list)
        for i in sorted(order, key=lambda j: values[j]):
            groups[key(i)].append(i)
        return [groups[key(i)].pop() for i in order[:budget]]
    arms = {'random': order[:budget], 'peak': matched(peak), 'committee': matched(scores['committee'])}
    # Match the entire distribution of coarse predicted force bins as well
    # as atom counts in the control for disagreement (one draw per slot).
    bins = np.searchsorted([.5, 2, 5, 10], peak)
    groups = defaultdict(list)
    for i in rng.permutation(len(rows)):
        groups[key(i), bins[i]].append(i)
    arms['stratified'] = [groups[key(i), bins[i]].pop() for i in arms['committee']]
    out.mkdir()
    report = {'pool': pool_digest, 'ledger': digest(folder/'pool.csv'), 'size': len(rows),
              'checkpoints': PINS, 'predictions': hashes}
    # Reveal DFT only for this retrospective check of the frozen selections.
    mse = np.add.reduceat(((forces.mean(axis=0)-ref)**2).sum(axis=1), starts)/(3*sizes)
    with (folder/'pool.xyz').open('rb') as f:
        for name, ids in arms.items():
            if len(set(ids)) != budget or any(key(a) != key(b) for a, b in zip(ids, arms['random'], strict=True)):
                raise ValueError('slot matching failed')
            path = out/f'{name}.xyz'
            with path.open('xb') as stream, (out/f'{name}.csv').open('x') as table:
                w = csv.writer(table, lineterminator='\n')
                w.writerow(['candidate', 'source_frame', 'uid', 'predicted_peak', 'disagreement_squared'])
                for i in ids:
                    f.seek(offsets[i])
                    data = f.read(offsets[i+1]-offsets[i])
                    if hashlib.sha256(data).hexdigest() != rows[i]['frame_sha256']:
                        raise ValueError('training labels changed')
                    stream.write(data)
                    w.writerow([i, rows[i]['frame'], rows[i]['uid'], peak[i], scores['committee'][i]])
            report[name] = dict(frames=budget, atoms=int(sizes[ids].sum()), sha256=digest(path),
                                sources=dict(Counter(rows[i]['shard'] for i in ids)),
                                overlap={a: len(set(ids).intersection(other)) for a, other in arms.items()},
                                predicted_bins=np.bincount(bins[ids], minlength=5).tolist(),
                                frame_RMS_meV_A=1000*np.sqrt(mse[ids].mean()))
    (out/'selection.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('root', type=Path)
    p.add_argument('folder', type=Path)
    s = sub.add_parser('select')
    s.add_argument('folder', type=Path)
    s.add_argument('predictions', type=Path)
    s.add_argument('out', type=Path)
    s.add_argument('--budget', type=int, default=2048)
    args = parser.parse_args()
    if args.operation == 'prepare':
        prepare(args.root, args.folder)
    else:
        select(args.folder, args.predictions, args.out, args.budget)
