#!/usr/bin/env python3
"""Score paired prediction directories on development data, not the independent lock.

Example: paired_screen.py --panel CACHE/loup-f-long120/panel --outdir FRESH \
    old=old42,old43,old44 new=new42,new43,new44
Each directory contains {matpes,omat24}.csv from loup_f_forces or
benchmark_external.py. Supply matching seeds in order; one directory per
model is also supported. Intervals condition on those fits. Pool errors,
not predictions; resample reduced formulas, not individual atoms.
"""

import argparse
from pathlib import Path

import numpy as np

import benchmark_external as be


def load(path, panel):
    with path.open() as f:
        header = next(line for line in f if not line.startswith('#'))
        if header.strip() != be.cf.COLUMNS:
            raise ValueError(f'{path}: wrong header')
        rows = np.loadtxt(f, delimiter=',')
    local = np.arange(len(panel.frame)) - np.repeat(np.cumsum(panel.length) - panel.length, panel.length)
    if not (rows.shape == (len(local), 9) and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], panel.frame) and np.array_equal(rows[:, 1], local)
            and np.array_equal(rows[:, 2], panel.z)
            and np.allclose(rows[:, 3:6], panel.ref, atol=1e-12, rtol=0)):
        raise ValueError(f'{path}: wrong order, labels or nonfinite predictions')
    return rows[:, 6:]


def paired(panel, key, groups, errors):
    head, stratum, subset, support = key
    mask, (frames, atoms, elements) = panel.masks[key]
    frame = panel.frame[mask]
    parents = {}
    for i in np.unique(frame):
        row = panel.rows[i]
        label = row['reduced_formula']
        if not label or parents.setdefault(row['parent'], label) != label:
            raise ValueError('A parent crosses formula groups')
    labels, index = np.unique([panel.rows[i]['reduced_formula'] for i in frame], return_inverse=True)
    # Average sufficient statistics over training seeds before bootstrapping.
    sse, mae = [], []
    for fits in errors:
        e = fits[:, mask, :]
        sse.append(np.bincount(index, (e * e).sum(axis=2).mean(axis=0)))
        mae.append(np.bincount(index, np.abs(e).sum(axis=2).mean(axis=0)))
    table = np.column_stack((3 * np.bincount(index), *sse, *mae))
    rng = np.random.default_rng(20261217)
    boot = np.empty((2001, table.shape[1]))
    boot[0] = table.sum(axis=0)
    for j in range(1, len(boot), 50):
        boot[j:j+50] = table[rng.integers(len(labels), size=(50, len(labels)))].sum(axis=1)
    n = len(groups)
    rms = np.sqrt(boot[:, 1:1+n] / boot[:, :1]) * 1000
    l1 = boot[:, 1+n:] / boot[:, :1] * 1000
    for k, name in enumerate(groups):
        delta = rms[:, k] - rms[:, 0]
        lo, hi = np.percentile(delta[1:], [2.5, 97.5])
        mae_delta = l1[:, k] - l1[:, 0]
        ml, mh = np.percentile(mae_delta[1:], [2.5, 97.5])
        yield dict(head=head, stratum=stratum, subset=subset, support=support, frames=frames,
                   atoms=atoms, elements=elements, formulas=len(labels), model=name, baseline=groups[0],
                   fits=len(errors[k]), RMSE_meV_A=rms[0, k], MAE_meV_A=l1[0, k], delta_RMSE=delta[0],
                   lo95_RMSE=lo, hi95_RMSE=hi, delta_MAE=mae_delta[0], lo95_MAE=ml, hi95_MAE=mh)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('--panel', type=Path, required=True)
    cli.add_argument('--outdir', type=Path, required=True)
    cli.add_argument('entry', nargs='+', metavar='NAME=DIR[,DIR...]')
    args = cli.parse_args()
    groups, paths = [], []
    for token in args.entry:
        name, dirs = token.split('=', 1)
        group = [Path(s).resolve(strict=True) for s in dirs.split(',')]
        if (not name or name in groups or len(group) != len(set(group))
                or (paths and len(group) != len(paths[0]))):
            cli.error('Use distinct names and directories, with equal numbers of paired fits')
        groups.append(name)
        paths.append(group)
    tables = Path(__file__).resolve().parents[2] / 'docs/loup_f'
    blind = be.table(tables, 'long120_blind.csv')
    coverage = be.table(tables, 'million_coverage.csv')
    panels = {h: be.Panel(args.panel/f'{h}.xyz', h, blind, coverage) for h in be.XYZ}
    be.baselines(tables, panels)
    summaries, results = [], []
    for h, p in panels.items():
        errors = []
        for name, fits in zip(groups, paths):
            current = []
            for i, folder in enumerate(fits):
                pred = load(folder/f'{h}.csv', p)
                current.append(pred - p.ref)
                summaries.extend(dict(fit=i, **row) for row in p.scores(name, pred))
            errors.append(np.stack(current))
        subsets = ([('low_force', 'low'), ('low_force', 'validation_low')] if h == 'matpes'
                   else [('general', 'all'), ('contact', 'heavy_rare_high')])
        for cat, subset in subsets:
            for pop in ['full', 'common']:
                results.extend(paired(p, (h, cat, subset, pop), groups, errors))
    args.outdir.mkdir(parents=True)
    be.write_csv(args.outdir/'force.csv', summaries)
    be.write_csv(args.outdir/'paired.csv', results)
    for r in results:
        if r['support'] == 'full':
            print(f"{r['stratum']}/{r['subset']} {r['model']} {r['RMSE_meV_A']:.2f} "
                  f"[{r['lo95_RMSE']:+.1f},{r['hi95_RMSE']:+.1f}]")


if __name__ == '__main__':
    main()
