#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fresh matched learning curves on the curve_split.py development slice. Run under GPU guard."""

import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import pilot_b0
from screen import HEADS, POLICY, fields, run, save, sha256

SPLIT = '70b9a257d806b1f6f12c6903c3cd776c831e1c4e25a7261c7f9e18065b419cf5'
DRAWS = {
    42: ['58a47dd7bdf2d969', 'ce22edeac05714b3', 'e70128bc1c00cfef', 'bd9118b8f2bf14f3'],
    43: ['316e4fe4898a4bbb', '2957364786bf1f63', '1667f4fafd6f435b', '03907f56ab3c6113'],
}
ARMS = ('B0', 'R1', 'R6')
STEPS = tuple(range(64, 513, 64))
# Prescribed build pins, not proof of a rebuild. The run receipt identifies
# the actual binary by SHA256; the scorer checks the executable across fits.
MD = '4d8c6b03da9879a2e42fed00588d66c67c37830d'
GYM = '27ec9d5083130aca777d1e9bde01bc3bbb8879f1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(split):
    path = split / 'split.json'
    require(sha256(path) == SPLIT, 'Different development slice')
    meta = json.loads(path.read_text())
    for name, value in meta['digests'].items():
        require(sha256(split / name) == value, f'Changed frame bytes: {name}')
    return meta


def experiment(cli):
    arms = cli.add_mutually_exclusive_group()
    arms.add_argument('--r2-only', action='store_true', help='secondary scalar-only control')
    arms.add_argument('--short-r6', action='store_true', help='one-epoch schedule sensitivity')


def directory(root, arm, seed, short=False):
    return root / ('short' if short else 'runs') / f'{arm}-{seed}'


def command(root, cache, seed, arm, short=False):
    split = root / 'split'
    data = [v for part in ('train', 'valid') for h in HEADS
            for v in (f'--{part}-head', f'{h}={split}/{part}-{h}.xyz')]
    data += ['--batch', '16', '--epoch-samples', '2048', '--epochs', '1' if short else '4']
    if arm == 'B0':
        args = pilot_b0.commands(cache, split, data)['train']
        args[args.index('--seed') + 1] = str(seed)  # legacy seed controls both RNGs
        return args
    return [str(root / 'gym/src/train/f3r/build/f3r_train'), '--arm', arm, *data,
            '--seed', str(seed), '--draw-seed', str(seed), '--microbatch', '16', *POLICY,
            '--data-threads', '8', '--timing', '--save-ema', 'final.f3r',
            '--save-state', 'state-{step}.bin', '--save-every', '64']


def exposure(log, seed, arm, short=False):
    count = 1 if short else 4
    terminal = count*128
    draws = fields(log, 'Draw')
    rows = fields(log, 'Work')
    require([d['hash'] for d in draws] == DRAWS[seed][:count] and len(rows) == count, 'Draw mismatch')
    edges = ('s1_edges', 's2_edges') if arm == 'B0' else ('edges',)
    for i, (w, d) in enumerate(zip(rows, draws, strict=True), 1):
        require([int(w[k]) for k in ('epoch', 'updates', 'structures', 'atoms')] ==
                [i, 128*i, 2048*i, 30124*i] and int(d['epoch']) == i and
                all(int(w[k]) == i*int(rows[0][k]) > 0 for k in edges), 'Unmatched exposure')
    if arm == 'B0':
        require('train=2048 valid=288 test=0' in log and '[Checkpoint] Saved final.loupf [OK]' in log
                and '[SOAP] centered projected variance' in log, 'Wrong B0 recipe')
    else:
        cfg, = fields(log, 'Config')
        require(cfg['arm'] == arm and cfg['narrow'] == '0' and cfg['supervision'] == '9f4b3c1a0e92c47f'
                and int(cfg['seed']) == int(cfg['draw_seed']) == seed and cfg['batch'] == cfg['microbatch'] == '16'
                and f'[EMA] updates={terminal} path=final.f3r' in log
                and [int(r['updates']) for r in fields(log, 'Snapshot')] == list(STEPS[:2*count]), 'Wrong fit or snapshots')
        for w in rows:
            rate = .0001 + .0029*.5*(1+math.cos(math.pi*int(w['updates'])/terminal))
            require(math.isclose(float(w['lr']), rate, rel_tol=1e-8) and w['complete'] == '1'
                    and math.isfinite(float(w['loss'])), 'Wrong schedule or loss')
    return {k:int(rows[-1][k]) for k in edges}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path, help='split/, gym/ and md/ workspace')
    cli.add_argument('seed', type=int, choices=DRAWS)
    experiment(cli)
    args = cli.parse_args()
    root, cache, seed = args.root.resolve(), args.cache.resolve(), args.seed
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],
                                  text=True).strip()
    common = None
    order = ARMS if seed == 42 else reversed(ARMS)
    if args.r2_only or args.short_r6:
        order = ('R2',) if args.r2_only else ('R6',)
    for arm in order:
        inputs(root / 'split')
        folder = directory(root, arm, seed, args.short_r6)
        folder.mkdir(parents=True)
        cmd = command(root, cache, seed, arm, args.short_r6)
        save(folder / 'command.json', dict(md=MD, gym=GYM, split=SPLIT, seed=seed, arm=arm,
                                            gpu=gpu, host=platform.node(), command=cmd, sha256=sha256(Path(cmd[0]))))
        start = time.perf_counter()
        run(folder, cmd, 'train.log')
        wall = time.perf_counter() - start
        log = folder / 'train.log'
        edges = exposure(log.read_text(), seed, arm, args.short_r6)
        if arm != 'B0':
            require(common is None or common == edges, 'F3R directed edge mismatch')
            common = edges
        ckpt = folder / ('final.loupf' if arm == 'B0' else 'final.f3r')
        inputs(root / 'split')
        receipt = dict(wall_s=wall, edges=edges, final=sha256(ckpt), log=sha256(log),
                       command=sha256(folder / 'command.json'))
        save(folder / 'fit.json', receipt)
        print('READY', ckpt, receipt, flush=True)


if __name__ == '__main__':
    main()
