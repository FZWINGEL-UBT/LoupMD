#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Can a cheap committee locate errors of a different trained architecture?

A retrospective diagnostic on development frames, NOT a source of training
examples. Each candidate is a whole structure. No DFT forces, reference
endpoint masks or target-model predictions enter the selectors. Compare to
uniform sampling and to the exact expectation at matched size/force quotas.
Committee disagreement: Smith et al., J. Chem. Phys. 148, 241733 (2018),
https://doi.org/10.1063/1.5023801. Release sources: benchmark_external_models.
"""

import argparse
import csv
from itertools import takewhile
from pathlib import Path

import numpy as np

import benchmark_external as be
import paired_screen as ps


def prediction(path, panel, teacher=None):
    if teacher is not None:
        with path.open() as f:
            lines = takewhile(lambda line: line.startswith('# '), f)
            header = dict(line[2:].rstrip().split('=', 1) for line in lines)
        if header['model'] != teacher or header['ckpt_sha256'] != be.models.CHECKPOINTS[teacher]:
            raise ValueError(f'wrong frozen release: {path}')
    return ps.load(path, panel)


def rankers(n, start, committee, teachers):
    # RMS and squared RMS induce the same order within each selector.
    mean = committee.mean(axis=0)
    power = np.einsum('ij,ij->i', mean, mean)
    peak = np.sqrt(np.maximum.reduceat(power, start))
    spread = committee.var(axis=0).sum(axis=1)
    scores = {'predicted_peak': peak, 'committee': np.add.reduceat(spread, start)/n}
    for name, forces in teachers.items():
        delta = forces - mean
        scores[name] = np.add.reduceat(np.einsum('ij,ij->i', delta, delta), start)/n
    return peak, scores


def compare(head, stratum, idx, panel, peak, scores, risk):
    # Equal weight per frame avoids purchasing more atoms by choosing large cells.
    # The bootstrap conditions on these fixed rankings, not on independent fits.
    n, size = len(idx), panel.length[idx]
    k = (n+5)//10
    formula = [panel.rows[i]['reduced_formula'] for i in idx]
    names, group = np.unique(formula, return_inverse=True)
    if not all(formula) or not k:
        raise ValueError('missing formula group or empty budget')
    rng = np.random.default_rng(20261217)
    label = 5*np.searchsorted([4, 8, 16, 32], size) + np.searchsorted([.5, 2, 5, 10], peak[idx])
    bins = np.bincount(label)
    error = risk[idx]
    weights = []
    rows = []
    # Ties are broken by a fixed, label-independent permutation of frame IDs.
    tie = rng.permutation(n)
    for name, score in scores.items():
        picked = np.lexsort((tie, -score[idx]))[:k]
        count = np.bincount(label[picked], minlength=len(bins))
        matched = count[label]/bins[label]
        chosen = np.zeros(n)
        chosen[picked] = 1
        weights.extend((chosen, matched))
        rows.append(dict(head=head, stratum=stratum, frames=n, formulas=len(names), budget=k,
                         selected_atoms=int(size[picked].sum()), selector=name))
    weights = np.array(weights).T
    np.testing.assert_allclose(weights.sum(axis=0), k)
    # Paired ratios of the structure-mean per-component MSE, grouped by formula.
    table = np.column_stack((weights*error[:, None], weights))
    totals = np.zeros((len(names), table.shape[1]))
    np.add.at(totals, group, table)
    samples = np.empty((2001, table.shape[1]))
    samples[0] = totals.sum(axis=0)
    for j in range(1, len(samples), 50):
        samples[j:j+50] = totals[rng.integers(len(names), size=(50, len(names)))].sum(axis=1)
    num, den = np.hsplit(samples, 2)
    if np.any(den == 0):
        raise ValueError('too few distinct selected formulas to bootstrap')
    rms = 1000*np.sqrt(num/den)
    for i, row in enumerate(rows):
        diff = rms[:, 2*i] - rms[:, 2*i+1]
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        row.update(uniform_RMS=1000*np.sqrt(error.mean()), matched_RMS=rms[0, 2*i+1],
                   selected_RMS=rms[0, 2*i], delta=diff[0], lo95=lo, hi95=hi,
                   frame_MSE_fraction=num[0, 2*i]/error.sum())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--committee', type=Path, nargs='+', required=True)
    parser.add_argument('--target', type=Path, nargs='+', required=True)
    parser.add_argument('--teacher', metavar='RELEASE=DIR', action='append', default=[])
    args = parser.parse_args()
    paths = args.committee + args.target
    if len(args.committee) < 2 or len({p.resolve(strict=True) for p in paths}) != len(paths):
        parser.error('need at least two committee members and disjoint, distinct fits')
    releases = dict(s.split('=', 1) for s in args.teacher)
    if len(releases) != len(args.teacher) or releases.keys() - be.models.CHECKPOINTS.keys():
        parser.error('duplicate or unknown release')
    tables = Path(__file__).resolve().parents[2]/'docs/loup_f'
    blind = be.table(tables, 'long120_blind.csv')
    coverage = be.table(tables, 'million_coverage.csv')
    rows = []
    for head in be.XYZ:
        panel = be.Panel(args.panel/f'{head}.xyz', head, blind, coverage)
        file = f'{head}.csv'
        start = np.cumsum(panel.length) - panel.length
        committee = np.stack([prediction(d/file, panel) for d in args.committee])
        teachers = {m: prediction(Path(d)/file, panel, m) for m, d in releases.items()}
        peak, scores = rankers(panel.length, start, committee, teachers)
        risk = np.zeros(len(start))
        for d in args.target:
            err = prediction(d/file, panel) - panel.ref
            risk += np.add.reduceat(np.einsum('ij,ij->i', err, err), start)
        risk /= 3*len(args.target)*panel.length
        strata = np.array([r['stratum'] for r in panel.rows])
        for name in np.unique(strata):
            rows.extend(compare(head, name, np.flatnonzero(strata == name), panel, peak, scores, risk))
    with args.output.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
