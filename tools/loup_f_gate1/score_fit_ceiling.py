#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Score paired OMat source-interference screens. Development data only.

score_fit_ceiling.py CACHE MATCHED FRESH RECIPE=RUN[,RUN...] ...
One group per size/recipe; same seed order and machine type within size.
Default: 24,576 updates. --visits instead requires exactly 16 passes.
Each RUN holds train.cmd, train.log, inputs.sha256, final.loupf and native
loup_f_forces dumps on the frozen matched pool and the full OMat panel.
The --mask-train-head matpes runs never need a MatPES force dump.
"""

import argparse
import csv
import hashlib
import re
import shlex
from collections import defaultdict
from pathlib import Path

import benchmark_external as be
import matched_train_gap as gap
import numpy as np
from fit_ceiling import PAIRS
from paired_screen import load, paired
from thermal_teacher import digest, require

METRICS = re.compile(r'  (Train|Valid) Head\[(\w+)\]: E=([\d.]+) meV/at +F=([\d.]+) meV/A '
                     r'+S=([\d.]+) meV/A\^3 \(nE=(\d+)\)')
WORK = ('epoch', 'updates', 'structures', 'atoms', 's1_edges', 's2_edges', 'tail_edges')


def audit(run, data, visits):
    cmd = shlex.split((run/'train.cmd').read_text())
    log = run/'train.log'
    lines = log.read_text().splitlines()
    seed = int(cmd[cmd.index('--seed')+1])
    files = (run/'inputs.sha256').read_text().splitlines()
    inputs = {Path(p).name: h for h, p in (x.split(maxsplit=1) for x in files)}
    training = [Path(cmd[i+1].split('=', 1)[1]).name for i, v in enumerate(cmd) if v == '--train-head']
    m, n = [data[t][0] for t in training]
    if n != 2*m or training != [f'matpes-{m}.xyz', f'omat24-{n}.xyz'] or any(
            inputs[t] != data[t][1] for t in training):
        raise ValueError(f'{run}: changed TRAIN bytes or order')
    if cmd[cmd.index('--draw-seed')+1] != str(seed) or cmd[cmd.index('--batch')+1] != '256':
        raise ValueError(f'{run}: wrong sampler')
    mask = '--mask-train-head' in cmd
    mask_lines = [x for x in lines if x.startswith('[Mask]')]
    if mask_lines != ([f'[Mask] head=matpes frames={m} active={n}'] if mask else []):
        raise ValueError(f'{run}: wrong source intervention')
    args = cmd[1:]
    for flag in ('--save-ckpt', '--mask-train-head'):
        if flag in args:
            i = args.index(flag)
            del args[i:i+2]
    config, = [x for x in lines if x.startswith('Config:')]
    norm = config.split('scale=')[1].split()[0]
    draws = [x for x in lines if x.startswith('[Draw]')]
    epochs = int(cmd[cmd.index('--epochs')+1])
    budget = 16*(n+m) if visits else 24576*256
    if epochs*(n+m) != budget or len(draws) != epochs or any(
            not re.fullmatch(rf'\[Draw\] epoch={i} hash=[0-9a-f]{{16}}', s) for i, s in enumerate(draws, 1)):
        raise ValueError(f'{run}: missing exposure receipts')
    audit_lines = [x for x in lines if x.startswith('[SOAP-Audit]')]
    if any('guarded=0 excess_blocks=0 ' not in x for x in audit_lines):
        raise ValueError(f'{run}: SOAP audit failed')
    curve = []
    for line in lines:
        if line.startswith('[Work]'):
            stat = dict(item.split('=') for item in line.split()[1:])
            row = {k: int(stat[k]) for k in WORK}
            if row['updates']*256 != row['structures'] or row['structures'] != row['epoch']*(m+n):
                raise ValueError(f'{run}: invalid work counters')
            row['train_s'] = float(stat['train_s'])
            curve.append(row)
        elif curve and (match := METRICS.fullmatch(line)):
            split, head, *scores, count = match.groups()
            if int(count) != (512 if split == 'Valid' else n if head == 'omat24' else m):
                raise ValueError(f'{run}: wrong label count')
            if mask and head == 'matpes':
                continue
            for key, value in zip('EFS', scores, strict=True):
                row[f'{split}_{head}_{key}'] = float(value)
    if ([r['epoch'] for r in curve] != [1, *range(epochs//8, epochs+1, epochs//8)] or
            len(audit_lines) != len(curve) or any(len(r) != len(WORK)+1+(6 if mask else 12) or
                                                not np.isfinite(list(r.values())).all() for r in curve)):
        raise ValueError(f'{run}: incomplete learning curve')
    identity = {'n': n, 'seed': seed, 'mask': int(mask), 'gpu': lines[0].split(' on ')[1], 'scale': norm,
                'draw_sha256': hashlib.sha256(('\n'.join(draws)+'\n').encode()).hexdigest(),
                'ckpt_sha256': digest(run/'final.loupf'), 'log_sha256': digest(log),
                'general_contact_sha256': digest(run/'omat24.csv'), 'matched_sha256': digest(run/'matched.csv')}
    exposure = (tuple(args), identity['gpu'], norm, identity['draw_sha256'], tuple(inputs.items()),
                [tuple(r[k] for k in WORK) for r in curve])
    return identity, exposure, curve


def score(cache, matched, out, entries, visits=False):
    docs = Path(__file__).resolve().parents[2]/'docs/loup_f'
    with (docs/'fit113_data.csv').open() as f:
        data = {x['file']: (int(x['frames']), x['sha256']) for x in csv.DictReader(f)}
    require(matched/'pairs.csv', PAIRS)
    panel = be.Panel(cache/'loup-f-long120/panel/omat24.xyz', 'omat24', be.table(docs, 'long120_blind.csv'),
                     be.table(docs, 'million_coverage.csv'))
    fits, curves, forces, intervals, matched_args = [], [], [], [], []
    by_size = defaultdict(dict)
    exposures, names, checkpoints = {}, set(), set()
    for token in entries:
        name, paths = token.split('=', 1)
        if not name or name in names:
            raise ValueError('duplicate or empty model name')
        names.add(name)
        runs = list(map(Path, paths.split(',')))
        matched_args.append(name+'='+','.join(str(p/'matched.csv') for p in runs))
        errors, seeds = [], []
        for run in runs:
            meta, exp, curve = audit(run, data, visits)
            n, seed, mask = meta['n'], meta['seed'], meta['mask']
            if (seed in seeds or meta['ckpt_sha256'] in checkpoints or
                    (seeds and (n, mask) != (fits[-1]['n'], fits[-1]['mask'])) or
                    exposures.setdefault((n, seed), exp) != exp):
                raise ValueError(f'{run}: unpaired, repeated or mixed fits')
            checkpoints.add(meta['ckpt_sha256'])
            seeds.append(seed)
            fits.append({'model': name, **meta, 'train_s': curve[-1]['train_s']})
            curves.extend({'model': name, 'n': n, 'seed': seed, **row} for row in curve)
            pred = load(run/'omat24.csv', panel)
            errors.append(pred-panel.ref)
            forces.extend({'seed': seed, **r} for r in panel.scores(name, pred))
        if mask in by_size[n]:
            raise ValueError('duplicate source intervention')
        by_size[n][mask] = (name, seeds, np.stack(errors))
    for n, groups in sorted(by_size.items()):
        a, b = groups[0], groups[1]
        if a[1] != b[1]:
            raise ValueError(f'{n}: unpaired seed order')
        for category, subset in [('general', 'all'), ('contact', 'heavy_rare_high')]:
            key = ('omat24', category, subset, 'full')
            for row in paired(panel, key, [a[0], b[0]], [a[2], b[2]]):
                intervals.append(row)
                print(row['model'], category, *(round(row[k], 2) for k in ('RMSE_meV_A', 'lo95_RMSE', 'hi95_RMSE')))
    out.mkdir()
    gap.score(matched, out/'gap.csv', matched_args)
    with (out/'curves.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=max(curves, key=len), lineterminator='\n')
        writer.writeheader()
        writer.writerows(curves)
    for tag, rows in [('selection', fits), ('force', forces), ('paired', intervals)]:
        gap.write(out/f'{tag}.csv', rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache', 'matched', 'out'):
        cli.add_argument(arg, type=Path)
    cli.add_argument('--visits', action='store_true', help='match 16 epochs rather than optimizer updates')
    cli.add_argument('entries', nargs='+')
    score(**vars(cli.parse_args()))
