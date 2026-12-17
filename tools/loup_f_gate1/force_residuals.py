#!/usr/bin/env python3
"""Diagnose development errors without fitting on the panel or making ensembles.

First argument in NAME=DIR[,DIR...] form is the common residual comparator.
Supply independent fits on the same distribution, not entries from one curve.
Projection is on the reference force, not the nearest bond. A zero reference
has no privileged direction, so the entire residual is in the remainder.
"""

import argparse
from pathlib import Path

import benchmark_external as be
import numpy as np
from ase.data import chemical_symbols
from paired_screen import load


def components(err, ref, control):
    """Return per-site sums of squares in (eV/A)^2 before component pooling."""
    norm = np.linalg.norm(ref, axis=1)
    axis = np.divide(ref, norm[:, None], out=np.zeros_like(ref), where=norm[:, None] > 0)
    proj = (err*axis).sum(axis=2)
    square = np.square(err).sum(axis=2).mean(axis=0)
    common = err.mean(axis=0)
    # Unbiased sample variance. MSE minus this term estimates the error
    # shared across fits, not an irreducible label floor. Keep negative values.
    spread = err.var(axis=0, ddof=1).sum(axis=1) if len(err) > 1 else np.zeros(len(ref))
    return np.column_stack((square, np.square(proj).mean(axis=0), proj.mean(axis=0), spread,
                            (common*control).sum(axis=1), np.square(control).sum(axis=1),
                            np.square(common).sum(axis=1), np.square(norm), (common*ref).sum(axis=1)))


def describe(v, fits):
    sse, parallel, signed, noise, dot, base2, mean2, ref2, bias = v.sum(axis=0)
    n = len(v)
    return {
        'atoms': n, 'RMSE_meV_A': 1000*np.sqrt(sse/(3*n)),
        'parallel_SSE_share': parallel/sse if sse else '', 'mean_parallel_meV_A': 1000*signed/n,
        'ref_slope': 1+bias/ref2 if ref2 else '',
        'residual_cosine': dot/np.sqrt(base2*mean2) if base2 and mean2 else '',
        'seed_variance_share': noise/sse if fits > 1 and sse else '',
        'shared_MSE_meV2_A2': 1e6*(sse-noise)/(3*n) if fits > 1 else '',
    }


def intervals(v, inv, fits):
    # Resample whole formulas, with the same draws across model groups.
    n = np.bincount(inv)
    stats = np.column_stack([np.bincount(inv, weights=v[:, k]) for k in (0, 1, 3)])
    rng = np.random.default_rng(20261217)
    samples = []
    for _ in range(40):
        rows = rng.integers(len(n), size=(50, len(n)))
        total, parallel, var = stats[rows].sum(axis=1).T
        if (total <= 0).any():
            raise ValueError('zero residual in a bootstrap replicate')
        samples.append(np.column_stack((parallel/total, var/total)))
    lo, hi = np.quantile(np.vstack(samples), [.025, .975], axis=0)
    return {'formulas': len(n), 'parallel_lo': lo[0], 'parallel_hi': hi[0],
            'variance_lo': lo[1] if fits > 1 else '', 'variance_hi': hi[1] if fits > 1 else ''}


def diagnose(panel, groups):
    summaries, elements, inputs = [], [], []
    control = None
    for name, paths in groups.items():
        files = [p/f'{panel.head}.csv' for p in paths]
        err = np.stack([load(f, panel) for f in files])-panel.ref
        if control is None:
            control = err.mean(axis=0)
        hashes = [be.cf.sha256(f) for f in files]
        if len(set(hashes)) != len(files):
            raise ValueError(f'{name}: repeated predictions cannot estimate seed variance')
        inputs.extend({'head': panel.head, 'model': name, 'fit': i, 'force_sha256': h,
                       'xyz_sha256': be.XYZ[panel.head]} for i, h in enumerate(hashes))
        data = components(err, panel.ref, control)
        for (head, cat, subset, support), (mask, _) in panel.masks.items():
            if support != 'full' or (cat, subset) not in {('general', 'all'), ('general', 'high'),
                                                           ('contact', 'heavy_rare_high'), ('low_force', 'low'),
                                                           ('low_force', 'validation_low')}:
                continue
            base = {'head': head, 'stratum': cat, 'subset': subset, 'model': name,
                    'comparator': next(iter(groups)), 'fits': len(paths)}
            z, frame, vals = panel.z[mask], panel.frame[mask], data[mask]
            _, inv = np.unique([panel.rows[i]['reduced_formula'] for i in frame], return_inverse=True)
            summaries.append(dict(**base, **describe(vals, len(paths)), **intervals(vals, inv, len(paths))))
            total = vals[:, 0].sum()
            for number in np.unique(z):
                which = z == number
                v = vals[which]
                elements.append(dict(**base, element=chemical_symbols[number], formulas=len(np.unique(inv[which])),
                                     SSE_share=v[:, 0].sum()/total, **describe(v, len(paths))))
    return summaries, elements, inputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel', required=True, type=Path)
    cli.add_argument('--outdir', required=True, type=Path)
    cli.add_argument('entry', nargs='+', metavar='NAME=DIR[,DIR...]')
    args = cli.parse_args()
    groups = {}
    for token in args.entry:
        name, _, spec = token.partition('=')
        if not name or not spec or name in groups:
            cli.error('expected distinct NAME=DIR[,DIR...] model groups')
        groups[name] = [Path(s).resolve(strict=True) for s in spec.split(',')]
    tables = Path(__file__).resolve().parents[2]/'docs/loup_f'
    blind = be.table(tables, 'long120_blind.csv')
    coverage = be.table(tables, 'million_coverage.csv')
    outputs = {'summary': [], 'elements': [], 'inputs': []}
    for head in be.XYZ:
        panel = be.Panel(args.panel/f'{head}.xyz', head, blind, coverage)
        for dst, rows in zip(outputs.values(), diagnose(panel, groups), strict=True):
            dst.extend(rows)
    args.outdir.mkdir()
    for key, rows in outputs.items():
        be.write_csv(args.outdir/(key+'.csv'), rows)
    for row in outputs['summary']:
        print(row['subset'], row['model'], *(f'{row[k]:.4f}' for k in
              ('RMSE_meV_A', 'parallel_SSE_share', 'mean_parallel_meV_A', 'ref_slope', 'residual_cosine')),
              row['seed_variance_share'])


if __name__ == '__main__':
    main()
