#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen four-direction residual diagnostic. Under gpu_guard.py, never a trainer.

Two independent four-column spaces and their union are tested on identical
inputs. The sole fitted quantity is a force-residual projection per V35 EMA.
No adaptive model selection, target-head transfer or DEV normalization.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np

from freeze import DOC, HEADS, MASKS, PLAN, check_files, million, require, rows
import paired_screen
from compare_forces import sha256

SPLIT = '483ce251b13478691007e408c182fc4dbc52688f6f1168daa90f64c25cda8f3a'
MODES = ('B0', 'old', 'joint', 'nested')
COLUMNS = ('Q0', 'S0_00', 'Q1', 'S1_11', 'a0', 'b0', 'a1', 'b1')
SITE_COLUMNS = COLUMNS[:4] + ('gain0', 'gain1', 'gain2', 'gain3')
STEPS = (2.**-10, 2.**-11)
RCOND = 1e-10


def indices(records):
    n = np.asarray([r['atoms'] for r in records])
    energy = np.cumsum(3*n + 7) - (3*n + 7)
    stress = (energy[:, None] + np.arange(1, 7)).ravel()
    force = np.ones(3*n.sum()+7*len(n), dtype=bool)
    force[energy] = force[stress] = False
    return energy, force, stress


def response(native, ckpt, split, meta, phase, audit, output, guard, controls):
    coeff = output / f'{phase}.audit'
    data = output / f'{phase}.f64'
    np.savetxt(coeff, audit)
    cmd = ['python3', guard, 'timeout', '35s', native, ckpt, coeff, data,
           *[split / f'{phase}-{h}.xyz' for h in HEADS]]
    if controls:
        cmd.extend(['--scalar-from', controls])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    print(proc.stdout, end='', flush=True)
    if proc.returncode:
        raise SystemExit(proc.returncode)
    return decode(data, meta, phase, proc.stdout)


def decode(data, meta, phase, log):
    match = re.search(r'^\[Response\] lift=(\S+) closure=(\S+)$', log, re.M)
    require(match, 'missing lift and closure checks')
    values = np.fromfile(data, '<f8').reshape(-1, 9 if phase == 'train' else 4)
    return group(values, meta, phase), dict(lift=float(match[1]), closure=float(match[2]), sha256=sha256(data))


def group(values, meta, phase):
    require(np.isfinite(values).all(), 'non-finite basis or residual')
    arrays = {}
    start = 0
    for head in HEADS:
        idx = indices(meta[phase][head])
        part = values[start:start+len(idx[1])]
        arrays[head] = {key: part[i] for key, i in zip('EFS', idx)}
        start += len(part)
    require(start == len(values), 'unexpected number of response rows')
    return arrays


def factor(a):
    # Direct thin SVD, never J.T @ J. Reject unmatched ranks; neither ridge
    # nor a pseudo-inverse threshold is chosen from the held-out results.
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    require(s[-1] > RCOND*s[0], f'rank deficient {s}')
    return u, s, vt


def projection(train):
    # Same weight per method, uniform over its force components. Not uniform
    # over frames, and not a local per-site or per-atom energy decomposition.
    m = np.concatenate([a['F']/np.sqrt(len(HEADS)*len(a['F'])) for a in train.values()])
    y = -m[:, 0]
    scale = np.linalg.norm(m[:, 1:], axis=0)
    require(np.all(scale > 0), 'inactive response column')
    x = m[:, 1:]/scale
    coeff = np.zeros((9, len(MODES)))
    coeff[0] = 1.
    stats = dict(column_rms=scale.tolist())
    for i, sub in enumerate((slice(0, 4), slice(4, 8), slice(None)), 1):
        u, s, vt = factor(x[:, sub])
        beta = vt.T @ ((u.T @ y)/s)
        coeff[1:, i][sub] = beta / scale[sub]
        stats[MODES[i]] = dict(rank=len(s), spectrum=s.tolist(), delta=coeff[1:, i].tolist())
    # Partial out the existing P14 directions on TRAIN and recover the full
    # nested solution independently (Frisch-Waugh-Lovell, no DEV operation).
    b, c = x[:, :4], x[:, 4:]
    q, _ = np.linalg.qr(b, mode='reduced')
    residual = c - q @ (q.T @ c)
    u, s, vt = factor(residual)
    conditional = vt.T @ ((u.T @ (y - q @ (q.T @ y)))/s)
    require(np.allclose(conditional, coeff[5:, 3]*scale[4:], rtol=1e-8, atol=1e-11),
            'partial and joint solves disagree')
    stats['conditional'] = dict(rank=len(s), spectrum=s.tolist(),
                                surviving_norm_fraction=np.linalg.norm(residual, axis=0).tolist())
    stats['weighted_rmse'] = (1000*np.linalg.norm(m @ coeff, axis=0)).tolist()
    require(stats['weighted_rmse'][3] <= min(stats['weighted_rmse'][:3])+1e-9, 'bad nested solve')
    return coeff, stats


def evaluate(arrays, coeff):
    metrics, forces = {}, {}
    for h, data in arrays.items():
        metrics[h] = {}
        for k, basis in data.items():
            errors = basis if coeff is None else basis @ coeff
            metrics[h][k] = (1000*np.sqrt(np.mean(errors**2, axis=0))).tolist()
            if k == 'F':
                forces[h] = errors.reshape(-1, 3, len(MODES))
    return metrics, forces


def parity(folder, meta, errors, ledger):
    """Compare only retained frames to the hash-pinned archived FP32 predictions."""
    checks = {}
    for h in HEADS:
        path = folder / (h+'.csv')
        million.require_hash(path, ledger[folder.name, h])
        with path.open() as stream:
            header = next(line for line in stream if not line.startswith('#'))
            require(header.strip() == 'frame,atom,Z,fx,fy,fz,pred_fx,pred_fy,pred_fz', path)
            a = np.loadtxt(stream, delimiter=',')
        records = meta['dev'][h]
        keep = np.isin(a[:, 0], [r['frame'] for r in records])
        a = a[keep]
        require(np.array_equal(a[:, 0], np.repeat([r['frame'] for r in records],
                                                  [r['atoms'] for r in records])) and
                np.array_equal(a[:, 1], np.concatenate([np.arange(r['atoms']) for r in records])), path)
        delta = errors[h][:, :, 0] - (a[:, 6:] - a[:, 3:6])
        checks[h] = float(np.sqrt(np.mean(delta**2)))
        require(checks[h] < 1e-5, f'{h}: archived F32 vs F64 RMS {checks[h]} eV/A')
    return checks


def contrasts(dev, forces, bucket, unseen=False):
    key = (*MASKS[bucket], 'full')
    head = key[0]
    records = dev[head]
    lengths = [r['atoms'] for r in records]
    frame = np.repeat(np.arange(len(records)), lengths)
    selected = np.zeros(len(frame), dtype=bool)
    for r, start in zip(records, np.cumsum(lengths)-lengths):
        if r['bucket'] == bucket and not (unseen and r['history_formula']):
            selected[start + np.asarray(r['sites'])] = True
    count = int(selected.sum())
    frames, which = np.unique(frame[selected], return_inverse=True)
    require(len(frames) == len({records[i]['reduced_formula'] for i in frames}) > 1, 'formula overlap')
    panel = SimpleNamespace(frame=frame, rows=records, masks={key: (selected, (len(frames), count, 0))})
    errors = np.stack([f[head] for f in forces])
    values = 1000*errors[:, selected]
    rms = np.sqrt(np.mean(values**2, axis=(1, 2)))
    sse = np.mean(np.sum(values**2, axis=2), axis=0)
    by_formula = np.stack([np.bincount(which, v) for v in sse.T], axis=1)
    loo = np.sqrt((sse.sum(axis=0)-by_formula)/(3*(count-np.bincount(which))[:, None]))
    result = dict(formulas=len(frames), sites=count, per_seed=rms.tolist(),
                  rmse=np.sqrt(np.mean(rms**2, axis=0)).tolist(), contrasts={})
    for b, variants in [(0, (1, 2, 3)), (1, (2, 3))]:
        group = [b, *variants]
        pairs = paired_screen.paired(panel, key, [MODES[j] for j in group], [errors[..., j] for j in group])
        next(pairs)
        for j, r in zip(variants, pairs, strict=True):
            delta = loo[:, j] - loo[:, b]
            result['contrasts'][MODES[j]+'-'+MODES[b]] = dict(
                rmse_delta=r['delta_RMSE'], ci95=[r['lo95_RMSE'], r['hi95_RMSE']],
                mae_delta=r['delta_MAE'], leave_one_range=[float(delta.min()), float(delta.max())])
    return result


def site_samples(native, guard, ckpt, split, meta, dest, tag, deltas):
    """Complete nonlinear E/F/S at the requested points, packed by frame."""
    phase = 'dev' if tag == 'dev' else 'train'
    frames = [r for h in HEADS for r in meta[phase][h]]
    # Keep packed order identical to the V40 controls. The 17-point
    # stencil is costlier than the two direct predictions.
    chunk = 1024 if tag == 'stencil' else len(frames)
    args = dest / (tag+'.txt')
    np.savetxt(args, deltas)
    rows, logs = [], []
    for lo in range(0, len(frames), chunk):
        hi = min(len(frames), lo+chunk)
        data = dest / f'{tag}-{lo}.raw'
        cmd = ['python3', guard, 'timeout', '35s', native, ckpt, args, data,
               *[split / f'{phase}-{h}.xyz' for h in HEADS], '--site-joint', str(lo), str(hi)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
        print(proc.stdout, end='', flush=True)
        if proc.returncode:
            raise SystemExit(proc.returncode)
        log = re.search(r'^\[Site\] samples=(\d+) seconds=(\S+) angular=(.+)$', proc.stdout, re.M)
        require(log and int(log[1]) == len(deltas), 'wrong or missing site dispatch')
        angular = [float(x) for x in log[3].split()]
        require(len(angular) == 12 and min(angular) > 0, 'missing angular directions')
        if logs:
            require(logs[0]['angular_norms'] == angular, 'changed hidden directions')
        logs.append(dict(first=lo, end=hi, seconds=float(log[2]), angular_norms=angular, sha256=sha256(data)))
        samples = np.fromfile(data, '<f8').reshape(-1, len(deltas))
        require(len(samples) == sum(7+3*r['atoms'] for r in frames[lo:hi]) and np.isfinite(samples).all(),
                'bad nonlinear responses')
        rows.append(samples)
    return (np.concatenate(rows) if len(rows) > 1 else rows[0]), logs


def stencil():
    # Order: B0, +h, -h for gains 0..3, then the same at h/2.
    points = np.zeros((17, 8))
    for k, step in enumerate(STEPS):
        points[1+8*k:9+8*k:2, 4:] = step*np.eye(4)
        points[2+8*k:9+8*k:2, 4:] = -step*np.eye(4)
    return points


def rms(a):
    return np.sqrt(np.mean(a*a, axis=0))


def site_columns(samples, basis, meta):
    lift = float(np.max(np.abs(samples[:, 0]-basis[:, 0])))
    require(lift < 1e-8, f'V42 lost B0 zero lift: {lift}')
    passes = []
    for k, step in enumerate(STEPS):
        values = samples[:, 1+8*k:9+8*k]
        passes.append((values[:, ::2]-values[:, 1::2])/(2*step))
    coarse, fine = passes
    stats = dict(lift=lift, steps=STEPS, convergence={})
    # Require convergence in every head, quantity and direction, rather
    # than letting the largest forces hide a bad energy or strain response.
    error = group(coarse-fine, meta, 'train')
    for h, data in group(fine, meta, 'train').items():
        stats['convergence'][h] = {}
        for key, x in data.items():
            size, diff = rms(x), rms(error[h][key])
            require(np.all(diff <= np.maximum(1e-8, 1e-3*size)), f'unstable tangent: {h}/{key}: {diff} vs {size}')
            stats['convergence'][h][key] = dict(rms=size.tolist(), error_rms=diff.tolist())
    basis[:, 5:] = fine
    return stats


def site_direct(native, guard, ckpt, split, meta, dest, phase, fixed, controls):
    actual, logs = site_samples(native, guard, ckpt, split, meta, dest, phase, fixed[1:])
    # Base and old-only are already known without a new V42 inference.
    if phase == 'train':
        old = np.column_stack((controls[:, 0], controls[:, 0]+controls[:, 1:5] @ fixed[0, :4]))
    else:
        old = controls[:, :2]
    predictions = np.column_stack((old, actual))
    path = dest / (phase+'-direct.f64')
    predictions.tofile(path)
    return group(predictions, meta, phase), dict(windows=logs, sha256=sha256(path))


def trust_report(train, direct, coeff):
    """TRAIN-only linearization check. Never rescale or line-search on DEV."""
    report = {}
    ok = True
    for i, mode in enumerate(MODES[2:], 2):
        per_head = {}
        for h, data in train.items():
            per_head[h] = {}
            for key, basis in data.items():
                base = basis[:, 0]
                linear = basis @ coeff[:, i]
                actual = direct[h][key][:, i]
                delta = actual-linear
                per_head[h][key] = dict(base=rms(base), actual=rms(actual),
                                        predicted_increment=rms(linear-base), attained_increment=rms(actual-base),
                                        discrepancy=rms(delta), mean_signed=float(np.mean(delta)),
                                        rmse_delta=rms(actual)-rms(linear))
        def aggregate(name):
            return rms(np.array([per_head[h]['F'][name] for h in HEADS]))
        baseline, predicted = aggregate('base'), aggregate('predicted_increment')
        require(min(baseline, predicted) > 0, 'degenerate force projection')
        size = aggregate('attained_increment') / baseline
        deviation = aggregate('discrepancy') / predicted
        ok = ok and size <= .10 and deviation <= .25
        report[mode] = dict(per_head=per_head, weighted_rmse=1000*aggregate('actual'),
                            relative_increment=size, relative_error=deviation)
    return dict(passed=bool(ok), modes=report)


def run(cache, split, native, output, guard, phase, scalar_from, site_from):
    million.require_hash(split/'split.json', SPLIT)
    meta = json.loads((split/'split.json').read_text())
    check_files(split, meta['files'])
    table = 'cross117_selection.csv'
    for name in (table, 'cross117_models.csv'):
        million.require_hash(DOC / name, PLAN['docs_sha256'][name])
    ledger = {(r['fit'], r['head']): r['force_sha256'] for r in rows('cross117_models.csv')}
    pins = {r['seed']: r['final_sha256'] for r in rows(table) if r['arm'] == PLAN['arm']}
    native = native.resolve()
    source = scalar_from or site_from
    columns = SITE_COLUMNS if site_from else COLUMNS
    if phase == 'train':
        output.mkdir()
        result = dict(split_sha256=SPLIT, train_native_sha256=sha256(native), modes=MODES, columns=columns,
                      history=meta['history'], seeds={})
        if scalar_from:
            result['scalar_slopes'] = [.5, -.25, .5, .25]
    else:
        result = json.loads((output/'frozen.json').read_text())
        require(result['split_sha256'] == SPLIT and tuple(result['columns']) == columns and
                tuple(result['modes']) == MODES, 'incompatible TRAIN projection')
        result['dev_native_sha256'] = sha256(native)
        require(('scalar_slopes' in result) == bool(scalar_from), 'changed joint family')
        if site_from:
            require(result['train_native_sha256'] == result['dev_native_sha256'], 'changed V42 binary')
            require(all(result['seeds'][s]['direct_train']['trust']['passed'] for s in PLAN['fits']),
                    'failed nonlinear TRAIN transfer gate; DEV prohibited')
    if source:
        # Never consult the V40 DEV receipt to prepare a TRAIN solve.
        name = 'frozen.json' if phase == 'train' else 'scores.json'
        reference = json.loads((source/name).read_text())
        require(reference['split_sha256'] == SPLIT and 'scalar_slopes' not in reference and
                tuple(reference['columns']) == COLUMNS and tuple(reference['modes']) == MODES,
                'incompatible V40 controls')
    forces = []
    for seed, folder in PLAN['fits'].items():
        ckpt = cache / folder / 'final.loupf'
        million.require_hash(ckpt, pins[seed])
        dest = output / seed
        controls = None
        if source:
            controls = source / seed / f'{phase}.f64'
            previous = reference['seeds'][seed]
            require(previous['checkpoint'] == pins[seed], 'different V40 parent')
            million.require_hash(controls, previous[phase+'_check']['sha256'])
        if phase == 'train':
            dest.mkdir()
            if site_from:
                basis = np.fromfile(controls, '<f8').reshape(-1, 9)
                samples, logs = site_samples(native, guard, ckpt, split, meta, dest, 'stencil', stencil())
                audit = site_columns(samples, basis, meta)
                del samples
                basis.tofile(dest/'train.f64')
                audit.update(windows=logs, sha256=sha256(dest/'train.f64'))
                train = group(basis, meta, 'train')
                print(seed, 'TRAIN tangent checks', audit['lift'], audit['convergence'], flush=True)
            else:
                train, audit = response(native, ckpt, split, meta, 'train', np.arange(1, 9)/32, dest, guard, controls)
            coeff, diagnostics = projection(train)
            metrics, _ = evaluate(train, coeff)
            result['seeds'][seed] = dict(checkpoint=pins[seed], train_check=audit, svd=diagnostics, train=metrics)
            if source:
                result['seeds'][seed]['v40_train_sha256'] = previous['train_check']['sha256']
                require(np.allclose(previous['svd']['old']['delta'], diagnostics['old']['delta'],
                                    rtol=1e-8, atol=1e-10), 'changed P14 projection')
            print(seed, 'weighted TRAIN F RMSE', diagnostics['weighted_rmse'], flush=True)
            if site_from:
                direct, info = site_direct(native, guard, ckpt, split, meta, dest, phase, coeff[1:, 1:].T, basis)
                info['trust'] = trust_report(train, direct, coeff)
                info['metrics'], _ = evaluate(direct, None)
                result['seeds'][seed]['direct_train'] = info
                print(seed, 'nonlinear gate', info['trust']['passed'],
                      {k: (v['weighted_rmse'], v['relative_increment'], v['relative_error'])
                       for k, v in info['trust']['modes'].items()}, flush=True)
            continue
        row = result['seeds'][seed]
        require(row['checkpoint'] == pins[seed], 'changed parent')
        million.require_hash(dest/'train.f64', row['train_check']['sha256'])
        fixed = np.asarray([row['svd'][mode]['delta'] for mode in MODES[1:]])
        if source:
            require(previous['train_check']['sha256'] == row['v40_train_sha256'], 'changed V40 controls')
            row['v40_dev_sha256'] = previous['dev_check']['sha256']
        if site_from:
            million.require_hash(dest/'train-direct.f64', row['direct_train']['sha256'])
            dev, row['dev_check'] = site_direct(native, guard, ckpt, split, meta, dest, phase, fixed,
                                               np.fromfile(controls, '<f8').reshape(-1, 4))
        else:
            dev, row['dev_check'] = response(native, ckpt, split, meta, 'dev', fixed, dest, guard, controls)
        row['dev'], errors = evaluate(dev, None)
        row['archive_force_rms_eV_A'] = parity(ckpt.parent, meta, errors, ledger)
        forces.append(errors)
    if phase == 'train':
        (output/'frozen.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        return
    result['scores'] = {k: contrasts(meta['dev'], forces, k) for k in ('general', 'rare', 'validation_low')}
    result['scores']['validation_low_unseen_formula'] = contrasts(meta['dev'], forces, 'validation_low', True)
    for name, value in result['scores'].items():
        print(name, value['rmse'], value['contrasts']['nested-old'])
    (output/'scores.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['train', 'dev'])
    parser.add_argument('guard', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    family = parser.add_mutually_exclusive_group()
    family.add_argument('--scalar-from', type=Path, help='V41 with frozen slopes; reuse controls from V40 output')
    family.add_argument('--site-from', type=Path, help='V42 tangents and nonlinear scores with V40 controls')
    run(**vars(parser.parse_args()))
