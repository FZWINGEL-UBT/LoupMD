#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Finite-window transport diagnostics for unwrapped fixed-cell STO cycles.

Einstein relation: D = lim_{t→∞} MSD(t)/(6t) in three dimensions. Report
slopes at two lag windows; neither establishes a converged diffusion constant.
Use the second axial Bragg peak of the perovskite repeat, averaged over axes.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from ase.io import iread


def mobility(x, spacing, max_lag):
    # Average squared displacements over time origins, not velocity seeds.
    lag = np.arange(1, int(max_lag / spacing) + 1)
    if len(lag) < 4 or lag[-1] > (len(x) - 1) // 2:
        raise ValueError('need at least four lags and two maximum lag spans')
    msd = np.array([3 * np.mean((x[k:] - x[:-k])**2) for k in lag])
    windows = np.array_split(np.arange(len(lag)), 2)
    return [np.polyfit(lag[idx] * spacing, msd[idx], 1)[0] / 6 for idx in windows]


def measure(path, repeat, start, end, lag):
    with path.open('rb') as src:
        digest = hashlib.file_digest(src, 'sha256').hexdigest()
    t, positions, bragg = [], [], []
    for frame in iread(path, index=':', format='extxyz'):
        if not t:
            if not frame.pbc.all() or frame.info['time_fs'] != 0:
                raise ValueError('expected periodic trajectory starting at zero')
            symbols = np.array(frame.get_chemical_symbols())
            cell = frame.cell.array.copy()
            if any((symbols == z).sum() != count * repeat**3 for z, count in [('Sr', 1), ('Ti', 1), ('O', 3)]) \
                    or len(frame) != 5 * repeat**3:
                raise ValueError('not the specified cubic STO repeat')
        elif not np.array_equal(cell, frame.cell) or not np.array_equal(symbols, frame.get_chemical_symbols()):
            raise ValueError(f'{path}: cell or atom order changed')
        t.append(float(frame.info['time_fs']) / 1000)
        positions.append(frame.positions)
        fractional = frame.get_scaled_positions(wrap=False)
        bragg.append(np.mean(abs(np.exp(4j * np.pi * repeat * fractional).mean(axis=0))**2))
    t = np.asarray(t)
    x = np.asarray(positions)
    if not np.isfinite(x).all() or len(t) < 2 or not (np.diff(t) > 0).all() or not (0 <= start < end <= t[-1]):
        raise ValueError(f'{path}: invalid trajectory or interval')
    mask = (t >= start) & (t <= end)
    window = t[mask]
    if (len(window) < 2 or window[0] != start or window[-1] != end
            or not np.allclose(np.diff(window), window[1] - window[0], rtol=1e-10, atol=1e-12)):
        raise ValueError('window must include both endpoints and be sampled uniformly')
    order = np.asarray(bragg)
    for z in ('Sr', 'Ti', 'O'):
        subset = x[:, symbols == z]
        msd = 3 * np.mean((subset - subset[0])**2, axis=(1, 2))
        early, late = mobility(subset[mask], window[1] - window[0], lag)
        yield {
            'path': path.stem, 'atoms': len(frame), 'element': z, 'sites': len(subset[0]),
            'start_ps': start, 'end_ps': end, 'last_ps': t[-1], 'spacing_ps': window[1] - window[0],
            'max_lag_ps': lag, 'initial_order': order[0], 'window_order': order[mask].mean(),
            'last_order': order[-1], 'end_MSD_A2': msd[mask][-1], 'last_MSD_A2': msd[-1],
            'early_slope_over_6_A2_ps': early, 'late_slope_over_6_A2_ps': late, 'trajectory_sha256': digest,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--repeat', type=int, required=True)
    parser.add_argument('--start-ps', type=float, required=True)
    parser.add_argument('--end-ps', type=float, required=True)
    parser.add_argument('--lag-ps', type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.lag_ps <= (args.end_ps - args.start_ps) / 2 or args.repeat <= 0:
        parser.error('require a positive repeat and a lag within half the time window')
    rows = [r for p in args.paths for r in measure(p, args.repeat, args.start_ps, args.end_ps, args.lag_ps)]
    with args.output.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
