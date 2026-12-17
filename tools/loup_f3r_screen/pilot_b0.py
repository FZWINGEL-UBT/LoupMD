#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Run archived Gate 1 on an existing tiny pilot's exact split. Integration only."""

import argparse
import json
from pathlib import Path
import platform
import re
import shlex
import subprocess

import report
from screen import BASE, HEADS, PILOT_DRAWS, digests, fields, pilot_split, run, save, sha256

# V35 P14 seed 42, as recorded by ready.sha256 and eval.sha256 in the original fit.
COMMAND = '4f223d85f5d8890b9cd3d402353a549ac22b8fc4ccf56051aa2eea7a0ff7feab'
BINARIES = {
    'loup_f_train': 'e3546f106c1057c5b2c269c09d669d0bb7c9784edc7ba3c8424bd623dfec46c0',
    'loup_f_forces': '9c4c3e8f98aff546379ccdf5d9f92bd1c4b0de703f091f7e982e37828404365c',
}


def commands(cache, split, data):
    source = cache / BASE['fits']['42'] / 'run.cmd'
    report.be.models.require_hash(source, COMMAND)
    bindir = source.parents[2] / 'tools/loup_f_gate1/bin'
    for name, digest in BINARIES.items():
        report.be.models.require_hash(bindir / name, digest)
    # Keep every original architecture, loss and optimizer switch. Replace the
    # dataset, exposure and output paths only. No shell expansion of run.cmd.
    old = iter(shlex.split(source.read_text()))
    if Path(next(old)).name != 'loup_f_train':
        raise ValueError('Wrong archived program')
    replaced = {'--train-head', '--valid-head', '--epoch-samples', '--balance-low', '--protect-tail',
                '--epochs', '--batch', '--save-ckpt', '--save-best'}
    keep = []
    for token in old:
        if token in replaced:
            next(old)
        else:
            keep.append(token)
    trainer = str(bindir / 'loup_f_train')
    valid = [item for h in HEADS for item in ('--valid-head', f'{h}={split}/valid-{h}.xyz')]
    return dict(train=[trainer, *data, *keep, '--save-ckpt', 'final.loupf'],
                reload=[trainer, '--load-ckpt', 'final.loupf', *valid],
                forces={h: [str(bindir / 'loup_f_forces'), 'final.loupf', h, f'{split}/valid-{h}.xyz']
                        for h in HEADS})


def metrics(text):
    rows = re.findall(r'Valid Head\[(\w+)\]: E=([\d.]+) meV/at\s+F=([\d.]+) meV/A\s+'
                      r'S=([\d.]+) meV/A\^3 \(nE=2\)', text)
    if tuple(row[0] for row in rows) != HEADS:
        raise ValueError('Missing per-head validation metrics')
    return {h: dict(E=float(e), F=float(f), S=float(s)) for h, e, f, s in rows}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('pilot', type=Path, help='completed narrow R1–R6 pilot')
    cli.add_argument('out', type=Path, help='fresh, separate B0 output directory')
    args = cli.parse_args()
    cache, pilot, out = (p.resolve() for p in (args.cache, args.pilot, args.out))
    summary = json.loads((pilot / 'summary.json').read_text())
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                   '--format=csv,noheader'], text=True).strip()
    if (summary['mode'] != 'pilot' or summary['plan']['seeds'] != [42] or summary['plan']['gpu'] != gpu
            or set(summary['tiny_validation_RMSE_milli']) != set(report.ARMS)
            or sha256(pilot / 'receipts.json') != summary['receipts_sha256']):
        raise ValueError('Need a completed tiny pilot on the same GPU class and driver')
    out.mkdir(parents=True)
    split = out / 'split'
    split.mkdir()
    data = pilot_split(cache, split)
    hashes = digests(split)
    if hashes != summary['plan']['split']:
        raise ValueError('Different input bytes from F3R')
    cmd = commands(cache, split, data)
    save(out / 'commands.json', cmd)
    run(out, cmd['train'], 'train.log')
    log = (out / 'train.log').read_text()
    exposure = summary['exposure']['42']
    draws = fields(log, 'Draw')
    work = fields(log, 'Work')
    if ([r['hash'] for r in draws] != PILOT_DRAWS or exposure['draws'] != PILOT_DRAWS
            or '[Checkpoint] Saved final.loupf [OK]' not in log or 'train=16 valid=4 test=0' not in log
            or '[SOAP] centered projected variance' not in log):
        raise ValueError('Wrong B0 recipe, draws or checkpoint')
    for i, d, w, reference in zip((1, 2), draws, work, exposure['work'], strict=True):
        if (int(w['epoch']) != i or int(d['epoch']) != i or
                any(int(w[k]) != reference[k] for k in ('updates', 'structures', 'atoms'))):
            raise ValueError(f'B0 exposure mismatch at epoch {i}')
    checkpoint = sha256(out / 'final.loupf')
    run(out, cmd['reload'], 'reload.log')
    scores = metrics((out / 'reload.log').read_text().split('[Eval-Only] Valid @ loaded EMA:')[1])
    if scores != metrics(log.rsplit('[Work] epoch=2 ', 1)[1]):
        raise ValueError('Stored EMA no longer reproduces terminal validation')
    for h in HEADS:
        run(out, cmd['forces'][h], f'{h}.csv')
        frames = report.labels(split / f'valid-{h}.xyz')
        force = report.pilot_force(out, h, frames)
        if abs(force - scores[h]['F']) > .005:
            raise ValueError(f'{h}: all-site force CSV disagrees with rounded reload metric')
        scores[h]['F_csv'] = force
    if sha256(out / 'final.loupf') != checkpoint or digests(split) != hashes:
        raise ValueError('Changed checkpoint or split')
    receipt = dict(mode='tiny-B0-integration-only', model='V35 P14', seed=42, host=platform.node(), gpu=gpu,
                   archived_command_sha256=COMMAND, binaries_sha256=BINARIES, split=hashes,
                   paired_pilot_sha256=sha256(pilot / 'summary.json'), draws=PILOT_DRAWS, work=work,
                   final_ema_sha256=checkpoint, validation_RMSE_milli=scores, evidence=digests(out),
                   differences='5.2 A lists; no microbatch; not capacity matched; E/F/S from rounded native reload',
                   qualification='none; not an accuracy comparison or rank')
    save(out / 'summary.json', receipt)
    print(out / 'summary.json')


if __name__ == '__main__':
    main()
