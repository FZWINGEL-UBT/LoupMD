#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Evaluate frozen snapshot selectors on other OMat24 TRAIN trajectories.

Use thermal_teacher.py reserve before fitting. Development only: disjoint from
acquisition by parent and reduced formula, not a held-out test of pretraining.
Each case is NAME=path/to/native.csv[,path/to/another_seed.csv,...]. Match
seed order across arms and repeat the same formula draw for all comparisons.
With --influence, also remove one complete formula at a time. This is a
sensitivity diagnostic, not another confidence interval or a selection rule.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from committee_train import read_forces
from thermal_teacher import QUERIES, RESERVE, digest, labels, panel


def evaluate(pool, reserve, predictions, output, influence=None):
    candidates = panel(pool)
    rows = panel(reserve, RESERVE)
    for key in ('parent', 'trajectory', 'uid', 'raw_mic_sha256', 'reduced_formula'):
        if {r[key] for r in candidates}.intersection(r[key] for r in rows):
            raise ValueError(f'overlap with acquisition by {key}')
    parents, counts = np.unique([r['parent'] for r in rows], return_counts=True)
    if len(parents) != RESERVE or not np.all(counts == QUERIES):
        raise ValueError('incomplete trajectories')
    frame, local, z, ref, _, _, _ = labels(reserve, rows)
    formulas, group = np.unique([r['reduced_formula'] for r in rows], return_inverse=True)
    new = np.array([int(r['new_formula']) for r in rows], bool)
    methods, errors, pins, profiles = [], [], [], []
    source = np.array([r['member'].split('/')[0] for r in rows])[frame]
    sources = np.unique(source)
    force = np.linalg.norm(ref, axis=1)
    pred = np.empty_like(ref)
    nfit = None
    for spec in predictions:
        name, csvs = spec.split('=', 1)
        paths = list(map(Path, csvs.split(',')))
        if name in methods or len(set(paths)) != len(paths) or len(paths) != (nfit or len(paths)):
            raise ValueError('mismatched fits')
        nfit = len(paths)
        methods.append(name)
        pins.append(';'.join(map(digest, paths)))
        residual = np.empty((nfit, len(z), 3))
        for sample, path in zip(residual, paths, strict=True):
            read_forces(path, frame, local, z, ref, pred)
            np.subtract(pred, ref, out=sample)
        sse = np.einsum('ijk,ijk->j', residual, residual)
        errors.append(sse)
        variance = residual.var(axis=0).sum(axis=1)*nfit
        for split, mask in [('all', np.ones(len(z), bool)), ('high', force >= 5)]:
            if not mask.any():
                continue
            total = sse[mask].sum()
            for src in ['all', *sources]:
                keep = mask if src == 'all' else mask & (source == src)
                if not keep.any():
                    continue
                e = residual[:, keep, :]
                by_formula = np.bincount(group[frame[keep]], weights=sse[keep])
                top = by_formula.argmax()
                profiles.append({
                    'model': name, 'fits': nfit, 'subset': split, 'source': src,
                    'formulas': len(np.unique(group[frame[keep]])), 'frames': len(np.unique(frame[keep])),
                    'atoms': int(keep.sum()), 'RMSE_meV_A': 1000*np.sqrt(by_formula.sum()/e.size),
                    'MAE_meV_A': 1000*np.abs(e).mean(), 'signed_meV_A': 1000*e.mean(),
                    'fraction_SSE': by_formula.sum()/total, 'fit_variance_fraction': variance[keep].sum()/by_formula.sum(),
                    'largest_formula': formulas[top], 'largest_fraction': by_formula[top]/by_formula.sum(),
                })
    squared = np.stack(errors)*1e6/(3*nfit)
    masks = {'all': np.ones(len(z), bool), 'new_formula': new[frame], 'low': force < .5, 'high': force >= 5}
    masks.update({src: source == src for src in sources})
    records, sensitivity = [], []
    for name, mask in masks.items():
        if not mask.any():
            continue
        groups, idx, atoms = np.unique(group[frame[mask]], return_inverse=True, return_counts=True)
        sse = np.stack([np.bincount(idx, weights=e[mask]) for e in squared], axis=1)
        total = sse.sum(axis=0)
        rmse = np.sqrt(total/atoms.sum())
        if influence and len(groups) > 1:
            # Drop the same formula from both numerator and denominator,
            # including all its frames and fits. Never average per-formula RMSE.
            omitted = np.sqrt((total-sse)/(atoms.sum()-atoms)[:, None])
        rng = np.random.default_rng(20261217)
        draws = np.empty((10000, len(methods)))
        for block in np.split(draws, 40):
            weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), len(block))
            block[:] = np.sqrt((weights @ sse)/(weights @ atoms)[:, None])
        frames = len(np.unique(frame[mask]))
        for b, baseline in enumerate(methods):
            if b and baseline not in ('random', 'stratified'):
                continue
            lo, hi = np.quantile(draws-draws[:, b:b+1], [.025, .975], axis=0)
            if influence and len(groups) > 1:
                dominant = sse[:, b].argmax()
                for i, method in enumerate(methods):
                    if i == b:
                        continue
                    delta = omitted[:, i]-omitted[:, b]
                    low, high = delta.argmin(), delta.argmax()
                    sensitivity.append({
                        'subset': name, 'formulas': len(groups), 'fits': nfit,
                        'model': method, 'baseline': baseline, 'delta_RMSE': rmse[i]-rmse[b],
                        'dominant_baseline': formulas[groups[dominant]],
                        'delta_without_dominant': delta[dominant],
                        'min_delta': delta[low], 'omit_for_min': formulas[groups[low]],
                        'max_delta': delta[high], 'omit_for_max': formulas[groups[high]],
                    })
            for i, method in enumerate(methods):
                records.append({
                    'subset': name, 'formulas': len(groups), 'frames': frames,
                    'atoms': int(mask.sum()), 'fits': nfit, 'model': method, 'baseline': baseline,
                    'RMSE_meV_A': rmse[i], 'delta_RMSE': rmse[i]-rmse[b], 'lo95_RMSE': lo[i],
                    'hi95_RMSE': hi[i], 'predictions_sha256': pins[i],
                })
    tables = [(output, records), (output.with_name(output.stem+'_sources.csv'), profiles)]
    if influence:
        if not sensitivity:
            raise ValueError('influence needs two models and two formulas')
        tables.append((influence, sensitivity))
    for path, table in tables:
        with path.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=table[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
    print(len(parents), 'parents', len(formulas), 'formulas', len(rows), 'frames', len(z), 'atoms')
    print('panel', digest(reserve/'ready.sha256'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pool', type=Path)
    cli.add_argument('reserve', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('predictions', nargs='+')
    cli.add_argument('--influence', type=Path, help='optional leave-one-formula-out sensitivity CSV')
    evaluate(**vars(cli.parse_args()))
