#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Score frozen start32 R1/R6 and archived public predictions on development only.

Use a fresh output directory. Without --md only freeze the identities (CPU);
with --md run the same selection and score it under the workstation guard.
Data: MatPES (arXiv:2503.04070), OMat24 (arXiv:2410.12771).
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from freeze import DOC, HEADS, MASKS, PLAN, SPEC, check_files, million, require, rows
import paired_screen as paired

be = paired.be
sha = be.cf.sha256
START = '062b99ab6ab8d84dedfdcacf0702f2eb02f67bdca45f8a8992a84c11ba4fae2f'
PROTOTYPES = 'c94b4b3e2e2ec2743c645b1c465876d053ad9ea79a03bca3a5a477378c0e3a21'
DRIVER = '13ba39cca24ef1f45511308db637c547aafc08045f82e01aba850c4eb010dc7f'
PUBLIC = {PLAN['reference']: PLAN['reference_path'],
          'DPA4-Mini-OMat24-v20260805': 'loup-f2-refs/dp-full/DPA4-Mini-OMat24-v20260805',
          'OAM-M-omat': 'loup-f2-refs/oam-full/OAM-M-omat'}
QUOTAS = {'general': 8, 'rare': 8, 'validation_low': 16}
SALT = 'F3R-start32-dev-v1:'


def blocks(path):
    with path.open('rb') as f:
        for line in f:
            yield line + b''.join(next(f) for _ in range(int(line) + 1))


def chemistry(atoms):
    counts = Counter(atoms.get_chemical_symbols())
    divisor = math.gcd(*counts.values())
    formula = ''.join(f'{k}{counts[k] // divisor}' for k in sorted(counts))
    return formula, tuple(sorted(n // divisor for n in counts.values()))


def geometry(atoms):
    # Ignore species as well as atom order. Also veto the entire composition
    # and anonymous stoichiometry, even when volume or distances change.
    distances = atoms.get_all_distances(mic=True)[np.triu_indices(len(atoms), 1)]
    values = np.r_[atoms.get_volume(), np.sort(distances)]
    return hashlib.sha256(np.rint(values * 1e5).astype('<i8').tobytes()).hexdigest()


def identity(atoms, uid, parent, source, stem):
    formula, shape = chemistry(atoms)
    require(parent == (atoms.info['mp_id'] if 'mp_id' in atoms.info else uid.split('_')[0]), uid)
    return dict(uid=uid, parent=parent, source=source, formula=formula,
                anonymous_counts=shape, prototype_stem=stem, geometry_sha256=geometry(atoms))


def smoke_boundary(cache, start, inputs):
    check_files(start / 'split', inputs)
    ledgers = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))['inputs']
    blocked = defaultdict(set)
    elements = defaultdict(set)
    audit = {}
    for head in HEADS:
        pin = ledgers[head + '_million']['csv']
        path = cache / pin['path']
        million.require_hash(path, pin['sha256'])
        parts = {}
        for split in ('train', 'valid'):
            xyz = start / 'split' / f'{split}-{head}.xyz'
            atoms = be.iread(xyz, format='extxyz', properties_parser=be.cf.properties)
            for i, (frame, raw) in enumerate(zip(atoms, blocks(xyz), strict=True)):
                uid = frame.info['matpes_id' if head == 'matpes' else 'sid']
                require(uid not in parts, f'duplicate in start32: {uid}')
                if head == 'matpes':
                    require(frame.info['split'] == 'train', uid)
                if split == 'train':
                    elements[head].update(frame.numbers)
                parts[uid] = (split, i, frame, hashlib.sha256(raw).hexdigest())
            require(len(parts) == (256 if split == 'train' else 272), xyz)
        seen = defaultdict(set)
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                uid = r['uid']
                if uid not in parts:
                    continue
                split, i, frame, digest = parts.pop(uid)
                require(r['frame_sha256'] == digest and r['shard'].startswith('train'), uid)
                stem = r['family'].partition(':')[0] if head == 'omat24' else None
                ident = identity(frame, uid, r['parent'], f"{r['shard']}:{r['key']}", stem)
                require(ident['formula'] == r['reduced_formula'], uid)
                for key, value in ident.items():
                    if value:
                        blocked[key].add(value)
                seen[split].add(uid)
                if head == 'matpes' and split == 'valid' and i == 15:
                    audit['matpes_valid_15'] = dict(uid=uid, parent=r['parent'], upstream=ident['source'],
                                                    million_frame=int(r['frame']), start32_train=uid in seen['train'])
                if not parts:
                    break
        require(not parts, f'{head}: start32 frames absent from million index')
        audit[head] = dict(ledger=pin, train=len(seen['train']), valid=len(seen['valid']),
                           train_elements=len(elements[head]), shared_ids=len(seen['train'] & seen['valid']))
    audit['distinct_excluded'] = {k: len(v) for k, v in blocked.items()}
    audit['split_sha256'] = inputs
    return blocked, elements, audit


def select(cache, panels, blocked, elements):
    path = cache / PLAN['development'] / 'prototypes.csv'
    million.require_hash(path, PROTOTYPES)
    with path.open(newline='') as f:
        stems = {r['uid']: r['prototype_stem'] for r in csv.DictReader(f)}
    selected = defaultdict(list)
    for bucket, quota in QUOTAS.items():
        head, cat, _ = MASKS[bucket]
        panel = panels[head]
        mask = panel.masks[(*MASKS[bucket], 'full')][0]
        offsets = np.r_[0, panel.length.cumsum()]
        order = sorted(range(len(panel.rows)), key=lambda i:
                       hashlib.sha256((SALT + panel.rows[i]['uid']).encode()).digest())
        count = 0
        for i in order:
            r, a = panel.rows[i], panel.atoms[i]
            source = r['source_zero_based']
            if r['stratum'] != cat or not source.startswith('validation.parquet:' if head == 'matpes' else 'val-'):
                continue
            indices = np.flatnonzero(mask[offsets[i]:offsets[i+1]])
            if not len(indices) or len(a) > 64 or not elements[head].issuperset(a.numbers):
                continue
            uid = r['uid']
            stem = stems[uid] if head == 'omat24' else None
            if head == 'omat24' and not stem:
                continue
            ident = identity(a, uid, r['parent'], source, stem)
            require(ident['formula'] == r['reduced_formula'], uid)
            if any(value in blocked[key] for key, value in ident.items() if value):
                continue
            for key, value in ident.items():
                if value:
                    blocked[key].add(value)
            selected[head].append(dict(frame=i, bucket=bucket, atoms=len(a),
                                       sites='all' if len(indices) == len(a) else indices.tolist(), **ident))
            count += 1
            if count == quota:
                break
        require(count == quota, f'insufficient eligible frames for {bucket}')
    return selected


def reference(cache, panel, name, ledger):
    path = cache / PUBLIC[name] / f'{panel.head}.csv'
    row, = [r for r in ledger if r['fit'] == name and r['head'] == panel.head]
    million.require_hash(path, row['force_sha256'])
    with path.open() as f:
        meta = {}
        for line in f:
            if not line.startswith('# '):
                break
            key, value = line[2:].strip().split('=', 1)
            meta[key] = value
    require(meta['model'] == name and meta['head'] == 'single'
            and meta['ckpt_sha256'] == row['model_sha256'] == be.models.CHECKPOINTS[name]
            and meta['xyz_sha256'] == be.XYZ[panel.head], str(path))
    return paired.load(path, panel), row['force_sha256']


def score(cache, start, out, md, model_pins, panels, selection):
    million.require_hash(md, DRIVER)
    check_files(DOC, {'cross117_models.csv': PLAN['docs_sha256']['cross117_models.csv']})
    ledger = rows('cross117_models.csv')
    scores, files = {}, {}
    for head, items in selection.items():
        p = panels[head]
        offsets = np.r_[0, p.length.cumsum()]
        frames = [r['frame'] for r in items]
        flat = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in frames])
        small = SimpleNamespace(z=p.z[flat], ref=p.ref[flat], length=p.length[frames],
                                frame=np.repeat(np.arange(len(frames)), p.length[frames]))
        xyz = out / f'{head}.xyz'
        wanted = set(frames)
        raw = {i: data for i, data in enumerate(blocks(cache / PLAN['development'] / xyz.name)) if i in wanted}
        with xyz.open('xb') as f:
            f.writelines(raw[i] for i in frames)
        files[xyz.name] = sha(xyz)
        errors = {}
        for name in PUBLIC:
            pred, digest = reference(cache, p, name, ledger)
            files[f'{name}/{head}.csv'] = digest
            errors[name] = pred[flat] - small.ref
        for arm in ('R1', 'R6'):
            ckpt = start / arm / 'final.f3r'
            million.require_hash(ckpt, model_pins[arm])
            csv_path = out / f'{arm}-{head}.csv'
            with csv_path.open('xb') as f:
                subprocess.run([md, '--mode', 'forces', '--precision', 'fp32', '--ckpt', ckpt,
                                '--head', head, '--xyz', xyz], stdout=f, check=True)
            files[csv_path.name] = sha(csv_path)
            errors[arm] = paired.load(csv_path, small) - small.ref
        for bucket in ('all_sites', *dict.fromkeys(r['bucket'] for r in items)):
            mask = np.ones(len(flat), dtype=bool) if bucket == 'all_sites' else p.masks[(*MASKS[bucket], 'full')][0][flat]
            # The contact mask and general mask are disjoint by construction.
            sites = int(mask.sum())
            n = len(np.unique(small.frame[mask]))
            require(n == (len(frames) if bucket == 'all_sites' else QUOTAS[bucket]), bucket)
            rates = {}
            for name, err in errors.items():
                e = err[mask] * 1000
                rates[name] = dict(RMSE=float(np.sqrt(np.mean(e * e))), MAE=float(np.abs(e).mean()))
            scores[f'{head}/{bucket}'] = dict(frames=n, sites=sites, components=3 * sites, meV_A=rates)
    return dict(mode='forces fp32', host=platform.node(), md_revision='ce0b95054c', md_sha256=DRIVER,
                checkpoints_sha256=model_pins, predictions_and_xyz_sha256=files, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--md', type=Path)
    args = parser.parse_args()
    cache = args.cache
    start = cache / 'loup-f3r-screen/start32'
    pilot = SPEC.with_name('screen_start32.json')
    million.require_hash(pilot, START)
    smoke = json.loads(pilot.read_text())
    blocked, elements, audit = smoke_boundary(cache, start, smoke['inputs'])
    blind = be.table(DOC, 'long120_blind.csv')
    coverage = be.table(DOC, 'million_coverage.csv')
    panels = {h: be.Panel(cache / PLAN['development'] / f'{h}.xyz', h, blind, coverage) for h in HEADS}
    selection = select(cache, panels, blocked, elements)
    args.out.mkdir(exist_ok=False)
    frozen = args.out / 'selection.json'
    frozen.write_text(json.dumps(selection, sort_keys=True, indent=2) + '\n')
    print('Selection SHA256', sha(frozen), flush=True)
    if args.md:
        pins = {k: smoke['arms'][k]['digests']['final.f3r'] for k in ('R1', 'R6')}
        pins.update({name: be.models.CHECKPOINTS[name] for name in PUBLIC})
        result = score(cache, start, args.out, args.md, pins, panels, selection)
        result.update(scope='Historical development only. No public model training exclusions verified.',
                      start32_sha256=START, start32_exclusion=audit, panel_xyz_sha256=be.XYZ,
                      prototypes_sha256=PROTOTYPES, ranking_sha256_prefix=SALT, selection_sha256=sha(frozen),
                      selected=selection)
        (args.out / 'release_slice.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
