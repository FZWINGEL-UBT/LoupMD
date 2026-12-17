#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Score paired fixed-geometry WBM-MatPES probes, not a relaxation benchmark.

Use a separate prefix for each prediction: NAME=DIR/STEM refers to
STEM.csv (oracle_panel) and STEM-forces.csv (loup_f_forces). Compare
MatPES PBE heads only. See https://arxiv.org/abs/2610.14891.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from ase.io import iread
from ase.units import GPa
from phonondb_pairs import digest
from pressure_dev import require_file

XYZ = '90cf109cc002842c90335d2fd49d2bfdbd606405fed30d5746e5118328789b45'
FRAMES = '7b05277d8091dc3cf6f2ab9916f508029f907952f9479f4ddbbecf6725ce03d7'


def reference(panel):
    with require_file(panel/'frames.csv', FRAMES).open() as f:
        info = list(csv.DictReader(f))
    atoms = list(iread(require_file(panel/'pressure.xyz', XYZ), format='extxyz'))
    count = np.array([len(a) for a in atoms])
    vol = np.array([a.get_volume() for a in atoms])
    h = np.array([float(i['enthalpy_eV']) for i in info])
    p = np.array([int(i['pressure_GPa']) for i in info])
    if not (len(info) == len(atoms) == 256 and np.array_equal(p.reshape(-1, 2), np.tile([25, 150], (128, 1)))):
        raise ValueError('incomplete pressure pairs')
    for key in ('parent', 'formula'):
        x = [r[key] for r in info]
        if x[::2] != x[1::2] or len(set(x)) != len(info)//2:
            raise ValueError(f'not paired by {key}')
    energy = np.array([a.get_potential_energy() for a in atoms])
    np.testing.assert_allclose(energy+p*GPa*vol, h, atol=1e-10, rtol=0)
    target = np.concatenate([np.column_stack((np.full(len(a), i), np.arange(len(a)),
                                               a.numbers, a.get_forces())) for i, a in enumerate(atoms)])
    return info, count, vol, p, energy, target


def load_model(prefix, ref):
    _, n, vol, p, energy, target = ref
    data = Path(f'{prefix}.csv')
    forces = Path(f'{prefix}-forces.csv')
    pred = np.genfromtxt(data, delimiter=',', names=True)
    table = np.loadtxt(forces, delimiter=',', skiprows=2)
    if (pred.shape != n.shape or table.shape != (n.sum(), 9) or not np.isfinite(table).all()
            or not np.isfinite(pred.view(float)).all() or not np.array_equal(pred['frame'], np.arange(len(n)))
            or not np.array_equal(pred['atoms'], n)):
        raise ValueError(f'{prefix}: invalid prediction')
    np.testing.assert_allclose(vol, pred['volume_A3'], rtol=1e-10, atol=0)
    np.testing.assert_allclose(table[:, :6], target, rtol=0, atol=1e-10)
    start = n.cumsum()-n
    f = table[:, 6:]
    native_rms = np.sqrt(np.add.reduceat((f*f).sum(axis=1), start)/(3*n))
    np.testing.assert_allclose(native_rms, pred['force_rms_eV_A'], rtol=5e-5, atol=1e-5)
    err = 1000*(f-target[:, 3:])
    # PV is identical on each fixed geometry. A difference of errors at
    # the two pressures cancels any constant elemental energy references.
    eh = 1000*(pred['energy_eV']-energy)/n
    dp = pred['pressure_eV_A3']/GPa-p
    terms = {'H_meV_at': eh, 'P_GPa': dp,
             'F_SSE': np.add.reduceat((err*err).sum(axis=1), start),
             'F_SAE': np.add.reduceat(abs(err).sum(axis=1), start),
             'F_sum': np.add.reduceat(err.sum(axis=1), start)}
    return terms, {'properties_sha256': digest(data), 'force_sha256': digest(forces)}


def metrics(terms, n):
    # Reduce over fitted models *after* constructing each error. Do
    # not let signs across seeds cancel before squaring or taking abs.
    result = {}
    for j, p in enumerate((25, 150)):
        for name in ('H_meV_at', 'P_GPa'):
            vals = terms[name][:, j::2]
            for k, x in [('bias', vals), ('MAE', abs(vals)), ('RMSE', vals*vals)]:
                result[p, f'{name}_{k}'] = (x.mean(axis=0), None, k == 'RMSE')
        for name, field in [('bias', 'F_sum'), ('MAE', 'F_SAE'), ('RMSE', 'F_SSE')]:
            result[p, f'F_meV_A_{name}'] = (terms[field][:, j::2].mean(axis=0), 3*n[j::2], name == 'RMSE')
    delta = terms['H_meV_at'][:, 1::2] - terms['H_meV_at'][:, ::2]
    result['span', 'H_meV_at_MAE'] = (abs(delta).mean(axis=0), None, False)
    result['span', 'H_meV_at_RMSE'] = ((delta**2).mean(axis=0), None, True)
    return result


def save(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def score(panel, out, specs):
    ref = reference(panel)
    info, n = ref[:2]
    # Resample whole formulas, retaining both pressures and every seed.
    m = len(info)//2
    weights = np.random.default_rng(20261217).multinomial(m, np.full(m, 1/m), size=10000)
    weights = np.vstack([np.ones(m), weights])
    by_frame, summary, identities = [], [], []
    control = {}
    groups = set()
    for spec in specs:
        name, raw = spec.split('=', 1)
        prefixes = raw.split(',')
        if not name or name in groups or not all(prefixes):
            raise ValueError('empty or duplicate group or fit')
        groups.add(name)
        # Native batch runs commonly use one directory per seed and a
        # shared stem. Never merge those fits in the frame-level ledger.
        paths = [Path(p) for p in prefixes]
        labels = [p.name for p in paths]
        if len(set(labels)) != len(labels):
            labels = [f'{p.parent.name}/{p.name}' for p in paths]
        if len(set(labels)) != len(labels) or len({p.resolve() for p in paths}) != len(paths):
            raise ValueError(f'{name}: duplicate or ambiguous fit prefixes')
        fits = []
        for prefix, fit in zip(paths, labels, strict=True):
            a, hashes = load_model(prefix, ref)
            identities.append(dict(group=name, fit=fit, **hashes))
            for i, row in enumerate(info):
                by_frame.append(dict(group=name, fit=fit, frame=i, parent=row['parent'],
                                     **{k: v[i] for k, v in a.items()}))
            fits.append(a)
        terms = {k: np.stack([a[k] for a in fits]) for k in fits[0]}
        for (p, metric), (x, count, rms) in metrics(terms, n).items():
            estimates = (weights @ x) / (m if count is None else weights @ count)
            if rms:
                estimates = np.sqrt(estimates)
            base = control.setdefault((p, metric), estimates)
            diff = estimates-base
            lo, hi = np.quantile(diff[1:], [.025, .975])
            summary.append({'group': name, 'fits': len(fits), 'formulas': m, 'pressure_GPa': p,
                            'metric': metric, 'value': estimates[0], 'delta_from_first': diff[0],
                            'lo95': lo, 'hi95': hi})
    out.mkdir()
    save(out/'summary.csv', summary)
    save(out/'errors.csv', by_frame)
    save(out/'files.csv', identities)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('spec', nargs='+', help='GROUP=PREFIX[,OTHER_SEED_PREFIX...]')
    args = parser.parse_args()
    score(args.panel, args.out, args.spec)
