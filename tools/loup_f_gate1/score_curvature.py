#!/usr/bin/env python3
"""Evaluate one signed Cartesian force difference per PhononDB DEV formula.

Inputs: the frozen release from phonondb_pairs.py and native loup_f_forces
or `external` outputs. No energies are available; never score dummy labels.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from benchmark_external import calculate, write_csv
from benchmark_external_models import CHECKPOINTS, load, require_hash
from compare_forces import COLUMNS, sha256

DEV = 'b4750c6141d4d1e1c2d5c216e2d82b5a8a38565636def029fccb45ce72ff4ed6'
INDEX = 'adc93f637b264c857354e1628af30c6a7b2e6516b85a2310b6fd4c9e7cf912c8'


def panel(folder):
    from ase.io import read

    require_hash(folder/'dev.xyz', DEV)
    require_hash(folder/'index.csv', INDEX)
    with (folder/'index.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'dev']
    atoms = read(folder/'dev.xyz', index=':')
    if len(atoms) != 2*len(rows) or len({r['reduced_formula'] for r in rows}) != len(rows):
        raise ValueError('incomplete or duplicate DEV formula')
    for i, r in enumerate(rows):
        a, b = atoms[2*i:2*i+2]
        vec = np.zeros_like(a.positions)
        vec[int(r['atom'])] = [float(r['d'+k]) for k in 'xyz']
        if (2*i != int(r['first_frame']) or not len(a) == len(b) == int(r['sites'])
                or not np.array_equal(a.numbers, b.numbers) or not np.array_equal(a.cell, b.cell)
                or not a.info['mp_id'] == b.info['mp_id'] == r['parent']
                or abs(np.linalg.norm(vec)-.01) > 1e-10
                or not np.allclose(a.positions-b.positions, 2*vec, atol=1e-10, rtol=0)):
            raise ValueError(f'wrong displacement at pair {i}')
    return rows, atoms


def external(args):
    _, atoms = panel(args.data)
    calc, info = load(args.model, args.weights, fetch=False)
    with args.output.open('x') as out:
        print('# ckpt_sha256='+info['ckpt_sha256'], file=out)
        print(COLUMNS, file=out)
        writer = csv.writer(out, lineterminator='\n')
        for i, frame in enumerate(atoms):
            ref = frame.get_forces()
            _, pred, _, _ = calculate(calc, frame)
            for j, z in enumerate(frame.numbers):
                writer.writerow((i, j, z, *ref[j], *pred[j]))
    print(args.model, info['ckpt_sha256'], sha256(args.output), flush=True)


def errors(path, rows, atoms, release):
    with path.open() as f:
        comment = next(f).strip()
        valid = comment == '# ckpt_sha256='+release if release else comment.startswith('# zbl=')
        if not valid or next(f).strip() != COLUMNS:
            raise ValueError(f'{path}: wrong model or columns')
        data = np.loadtxt(f, delimiter=',')
    if data.shape != (sum(map(len, atoms)), 9) or not np.isfinite(data).all():
        raise ValueError(f'{path}: incomplete or nonfinite predictions')
    offset = 0
    for i, r in enumerate(rows):
        n = int(r['sites'])
        idx = int(r['atom'])
        pair = data[offset:offset+2*n].reshape(2, n, 9)
        offset += 2*n
        for side, part in enumerate(pair):
            j = 2*i+side
            if (not (part[:, 0] == j).all() or not np.array_equal(part[:, 1], np.arange(n))
                    or not np.array_equal(part[:, 2], atoms[j].numbers)
                    or not np.allclose(part[:, 3:6], atoms[j].get_forces(), atol=1e-12, rtol=0)):
                raise ValueError(f'{path}: changed reference/order at frame {j}')
        # H*u = -[F(R+d*u)-F(R-d*u)]/(2*d). F is in eV/A, d=0.01 A.
        diffs = (pair[1, :, 3:]-pair[0, :, 3:]) / .02
        ref, pred = diffs[:, :3], diffs[:, 3:]
        unit = np.array([float(r['d'+k]) for k in 'xyz']) / .01
        yield (n, np.sum((pred-ref)**2), np.sum(ref**2), np.sum(pred*ref),
               np.sum((pair[:, :, 6:]-pair[:, :, 3:6])**2), ref[idx]@unit, pred[idx]@unit)


def score(args):
    rows, atoms = panel(args.data)
    results, details = [], []
    # One row per formula. Resample pairs together, recomputing the site denominator.
    draw = np.random.default_rng(20261217).integers(len(rows), size=(4000, len(rows)))
    for spec in args.models:
        key, value = spec.split('=', 1)
        release = CHECKPOINTS.get(key)
        if release:
            checkpoint = release
        else:
            key, checkpoint = key.split(':', 1)
            if key in CHECKPOINTS or len(bytes.fromhex(checkpoint)) != hashlib.sha256().digest_size:
                raise ValueError('expected NAME:checkpoint_sha256=prediction.csv')
        if any(m['model'] == key for m in results):
            raise ValueError(f'duplicate model {key}')
        path = Path(value)
        sites, sse, norm, dot, raw, k, khat = np.array(list(errors(path, rows, atoms, release))).T
        dk = khat-k
        dist = np.sqrt(sse[draw].sum(axis=1)/(3*sites[draw].sum(axis=1)))
        if not results:
            baseline = dist
        lo, hi = np.quantile(dist-baseline, [.025, .975])
        rec = {'model': key, 'formulas': len(rows), 'sites': int(sites.sum()),
               'force_rmse_meV_A': 1000*np.sqrt(raw.sum()/(6*sites.sum())),
               'response_rmse_eV_A2': np.sqrt(sse.sum()/(3*sites.sum())),
               'relative_response_error': np.sqrt(sse.sum()/norm.sum()), 'through_origin_slope': dot.sum()/norm.sum(),
               'longitudinal_rmse_eV_A2': np.sqrt(np.mean(dk**2)), 'longitudinal_bias_eV_A2': dk.mean(),
               'longitudinal_p95_abs_eV_A2': np.quantile(abs(dk), .95),
               'baseline': args.models[0].split('=')[0].split(':')[0], 'delta_lo95': lo, 'delta_hi95': hi,
               'checkpoint_sha256': checkpoint, 'predictions_sha256': sha256(path), 'xyz_sha256': DEV}
        results.append(rec)
        details.extend({'model': key, 'parent': row['parent'], 'formula': row['reduced_formula'],
                        'sites': row['sites'], 'response_sse': sse[i], 'dft_squared_norm': norm[i],
                        'dft_longitudinal': k[i], 'model_longitudinal': khat[i]} for i, row in enumerate(rows))
        print(key, 'force %.2f response %.4f slope %.4f k_bias %.4f [%.4f,%.4f]' %
              (rec['force_rmse_meV_A'], rec['response_rmse_eV_A2'], rec['through_origin_slope'], dk.mean(), lo, hi))
    args.output.mkdir()
    write_csv(args.output/'curvature.csv', results)
    write_csv(args.output/'per_formula.csv', details)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    for fn in (score, external):
        sub = modes.add_parser(fn.__name__)
        sub.set_defaults(fn=fn)
        sub.add_argument('data', type=Path)
        sub.add_argument('output', type=Path)
        if fn is score:
            sub.add_argument('models', nargs='+', help='NAME:checkpoint_sha256=forces.csv or RELEASE=forces.csv')
        else:
            sub.add_argument('model', choices=list(CHECKPOINTS))
            sub.add_argument('weights', type=Path)
    args = cli.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
