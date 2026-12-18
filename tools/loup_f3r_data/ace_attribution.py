#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen V44 path ablations on signed long120 DEV. Only predict requires a GPU guard."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

import development as dev
from freeze import HEADS, MASKS, PLAN, check_files, million, require
import rotate
import rotate_development as study
from rotate_effects import SEEDS

ARMS = ('BF', 'BT')
CUTS = ('all', 'quartic')
MASK_NAMES = ('general', 'rare', 'low')
PREDECLARATION = '867c1af889637222b50365dc31a1760ccaf0fe12'


def mute(source, dest, cut):
    """Change just selected rows at the end of the EMA, never its live counterpart."""
    require(cut in CUTS, 'Unknown ACE intervention')
    size = rotate.WIDTH['B'] - rotate.ACE
    require(size == 16*8*80, 'Different V44 mixer shape')
    data = source.read_bytes()
    offset = len(data) - size*8
    mixer = np.frombuffer(data, '<f8', offset=offset).reshape(16, 8, 80)
    require(np.isfinite(mixer).all() and np.any(mixer != 0, axis=(0, 2)).all(), 'Inert or invalid field')
    start = 6 if cut == 'quartic' else 0
    edited = mixer.copy()
    edited[:, start:] = 0
    with dest.open('xb') as f:
        f.write(memoryview(data)[:offset])
        f.write(edited)
    with dest.open('rb') as f:
        require(f.read(offset) == memoryview(data)[:offset] and f.read() == edited.tobytes(),
                'Checkpoint changed outside selected EMA mixer rows')
    removed = mixer[:, start:]
    return dict(sha256=dev.sha256(dest), offset=offset, changed=int(np.count_nonzero(removed)),
                removed_norm=float(np.linalg.norm(removed)))


def errors(path, panel):
    with path.open() as f:
        require(f.readline().strip() == '# zbl=2', 'Missing shifted ZBL core')
    return dev.paired.load(path, panel) - panel.ref


def parity(before, replay, same):
    d = replay - before
    rms, peak = np.sqrt(np.mean(d*d)), np.max(np.abs(d))
    require(rms <= 1e-6 and peak <= 2e-5,
            f'Intact replay out of tolerance: RMS {rms}, peak {peak} eV/A')
    return dict(file_equal=same, rms_eV_A=rms, peak_eV_A=peak)


def evaluate(model, baseline, original, panel, data, dest, executable):
    """On CPU replay all intervention fingerprints and re-read authenticated predictions."""
    predicting = executable is not None
    if predicting:
        dest.mkdir()
        pins = {}
    else:
        pins = dev.load(dest/'inference.json')['files']
    result = dict(files={}, interventions={}, parity={})
    predictions = {}
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        for variant in ('intact', *CUTS):
            ckpt = model
            if variant in CUTS:
                ckpt = Path(tmp)/f'{variant}.loupf'
                result['interventions'][variant] = mute(model, ckpt, variant)
            predictions[variant] = {}
            for h in HEADS:
                name = f'{variant}-{h}.csv'
                path = dest/name
                if predicting:
                    with path.open('x') as out:
                        subprocess.run([executable, ckpt, h, panel/f'{h}.xyz'], stdout=out, cwd=dest, check=True)
                else:
                    million.require_hash(path, pins[name])
                digest = dev.sha256(path) if predicting else pins[name]
                result['files'][name] = digest
                values = errors(path, data[h])
                predictions[variant][h] = values
                if variant == 'intact':
                    result['parity'][h] = parity(original[h], values, digest == baseline['files'][f'{h}.csv'])
    if predicting:
        dev.save(dest/'inference.json', result)
    else:
        require(result == dev.load(dest/'inference.json'), 'Changed ablation or prediction receipt')
    return result, predictions


def summarize(data, group):
    """Pair seeds on identical components. Always subtract Training's signed errors."""
    output = {}
    for mask_name in MASK_NAMES:
        key = (*MASKS[mask_name], 'full')
        h = key[0]
        panel = data[h]
        mask, population = panel.masks[key]
        before = group['signed']
        def rms_change(after):
            return np.array([dev.force_metrics(a[h][mask]-b[h][mask])['rmse']
                             for a, b in zip(after, before, strict=True)])
        noise = rms_change(group['intact'])
        pooled_noise = np.sqrt(np.mean(noise**2))
        row = dict(population=list(map(int, population)), replay_rms=noise.tolist(), pooled_replay_rms=pooled_noise)
        for cut in CUTS:
            after = group[cut]
            c = dev.contrast(panel, key, ['signed', cut], (before, after))
            rmse0 = np.array([dev.force_metrics(e[h][mask])['rmse'] for e in before])
            values = np.asarray(c['per_seed'])
            row[cut] = dict(**c, delta_mse=c['rmse'][1]**2-c['rmse'][0]**2,
                            per_seed_delta_mse=(values[:, 0]*(2*rmse0+values[:, 0])).tolist(),
                            resolved=bool(c['prediction_rms'] > max(1e-5, 10*pooled_noise)),
                            per_seed_resolved=(values[:, 2] > np.maximum(1e-5, 10*noise)).tolist())
        output[mask_name] = row
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'score', 'verify'))
    cli.add_argument('cache', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--epochs', type=int, required=True, choices=(24, 72))
    cli.add_argument('--training', required=True, help='Approved terminal TRAIN report SHA-256')
    cli.add_argument('--development', required=True, help='Approved terminal DEV report SHA-256')
    args = cli.parse_args()
    cache, out, epoch = args.cache.resolve(), args.out.resolve(), args.epochs
    root = cache/f'loup-f3r-rotate-e{epoch}'
    scores = cache/f'loup-f3r-mature/development/rotate-e{epoch}'
    report = scores/f'rotate_development_e{epoch}.json'
    million.require_hash(report, args.development)
    signed = dev.load(report)
    train = signed['training']
    require(train['training_report'] == args.training and signed['panel'] == dev.be.XYZ and
            signed['seeds'] == list(SEEDS), 'Different study, panel or seeds')
    old = None
    if epoch == 72:
        prior = scores.parent/'rotate-e24/rotate_development_e24.json'
        million.require_hash(prior, train['e24'])
        old = dev.load(prior)
        require(old['screen']['diagnostic'] == 'B', 'H72 was not selected for V44')
    _, _, mode = study.study(root, epoch, args.training, old)
    require((mode.engine, mode.source) == (signed['engine'], signed['source']), 'Native source changed')
    panel = cache/PLAN['development']
    check_files(panel, {h+'.xyz':v for h,v in dev.be.XYZ.items()})
    data = dev.panels(cache)
    host, device, sm = signed['device']
    identity = dict(training=args.training, development=args.development, epochs=epoch,
                    script=dev.sha256(Path(__file__)), predeclaration=PREDECLARATION,
                    source=mode.source, engine=mode.engine, device=signed['device'],
                    binary=mode.binaries[sm]['loup_f_forces'], panel=signed['panel'])
    predicting = args.stage == 'predict'
    executable = None
    if predicting:
        tools, actual, binaries = dev.driver(root, mode)
        require((host, device, mode.binaries[sm]) == (platform.node(), actual, binaries),
                'Replay must use the signed host, GPU UUID, driver and build')
        executable = tools/'loup_f_forces'
        out.mkdir()
        dev.save(out/'identity.json', identity)
    else:
        require(dev.load(out/'identity.json') == identity, 'Changed replay dependencies')
    result = dict(**identity, runs={}, effects={}, seeds=SEEDS,
                  units=dict(force='meV/A', delta_mse='(meV/A)^2', parity='eV/A',
                             per_seed=['delta_rmse','delta_mae','prediction_rms'],
                             intervals=['pooled','formula_p025','formula_p975'],
                             population=['frames','sites','elements'], direction='mute minus signed intact'))
    for arm in ARMS:
        group = {k:[] for k in ('signed','intact',*CUTS)}
        for seed in SEEDS:
            name = f'{arm}-{seed}'
            million.require_hash(root/'runs'/name/'fit.json', train['fits'][name]['fit'])
            fit = dev.fit(root, name, mode)
            devices = set()
            row, original = study.read_point(scores, name, epoch, fit, data, devices, mode)
            require(row == signed['points'][name][str(epoch)] and devices == {tuple(signed['device'])} and
                    row['model'] == train['fits'][name]['final'], 'Different signed intact result')
            model = fit[0]/f'epoch-{epoch}.loupf'
            baseline = dev.load(scores/name/str(epoch)/'inference.json')
            info, predictions = evaluate(model, baseline, original, panel, data, out/name, executable)
            million.require_hash(model, row['model'])
            result['runs'][name] = dict(**info, model=row['model'], original=row['receipt'],
                                        receipt=dev.sha256(out/name/'inference.json'))
            if not predicting:
                group['signed'].append(original)
                for variant in predictions:
                    group[variant].append(predictions[variant])
            print(name, info['parity'], flush=True)
        if not predicting:
            result['effects'][arm] = summarize(data, group)
    if predicting:
        dev.save(out/'predictions.json', result['runs'])
        return
    require(result['runs'] == dev.load(out/'predictions.json'), 'Changed predictions')
    path = out/f'ace_attribution_e{epoch}.json'
    if args.stage == 'score':
        dev.save(path, result)
    else:
        require(dev.load(path) == json.loads(json.dumps(result,allow_nan=False)), 'Changed attribution')
    print(dev.sha256(path))


if __name__ == '__main__':
    main()
