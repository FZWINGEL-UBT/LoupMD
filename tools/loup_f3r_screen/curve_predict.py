#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Read exact periodic states, export EMA and predict full development slice under GPU guard."""

import argparse
import json
from pathlib import Path
import time

import pilot_b0
from curve_fit import ARMS, DRAWS, STEPS, command, directory, experiment, exposure, inputs, require
from screen import HEADS, digests, fields, run, save, sha256


def verify(folder, arm, seed, short=False):
    fit = json.loads((folder / 'fit.json').read_text())
    for key, name in [('command','command.json'), ('log','train.log'),
                      ('final','final.loupf' if arm == 'B0' else 'final.f3r')]:
        require(sha256(folder / name) == fit[key], f'Changed {name}')
    exposure((folder/'train.log').read_text(), seed, arm, short)
    return fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('seed', type=int, choices=DRAWS)
    experiment(cli)
    args = cli.parse_args()
    root, cache, seed = args.root.resolve(), args.cache.resolve(), args.seed
    split = root / 'split'
    inputs(split)
    md = root / 'md/build/loup_f3r_md/sm_89/loup_f3r_md'
    reader = root / 'curve_ema'
    legacy = pilot_b0.commands(cache, split, [])['forces']
    steps = STEPS[:2] if args.short_r6 else STEPS
    order = ('R2',) if args.r2_only else ('R6',) if args.short_r6 else ARMS
    for arm in order:
        folder = directory(root, arm, seed, args.short_r6)
        fit = verify(folder, arm, seed, args.short_r6)
        start = time.perf_counter()
        receipt = dict(final=fit['final'], models={}, predictions={})
        if arm != 'B0':
            recipe = command(root, cache, seed, arm, args.short_r6)
            require(recipe == json.loads((folder/'command.json').read_text())['command'], 'Different recipe')
            run(folder, [str(reader), *recipe[1:]], 'export.log')
            require(sha256(folder / f'ema-{steps[-1]}.f3r') == fit['final'], 'Terminal EMA mismatch')
            rows = fields((folder/'export.log').read_text(), 'Saved')
            require([int(r['step']) for r in rows] == list(steps), 'Missing update')
            receipt.update(reader=sha256(reader), driver=sha256(md), export=sha256(folder/'export.log'))
        for step in ((512,) if arm == 'B0' else reversed(steps)):
            out = folder / f'pred-{step}'
            out.mkdir()
            model = folder / ('final.loupf' if arm == 'B0' else f'ema-{step}.f3r')
            receipt['models'][step] = sha256(model)
            for h in HEADS:
                cmd = ([legacy[h][0], str(model), *legacy[h][2:]] if arm == 'B0' else
                       [str(md), '--mode', 'forces', '--precision', 'fp32', '--ckpt', str(model),
                        '--head', h, '--xyz', str(split / f'valid-{h}.xyz'), '--properties', f'{h}_frames.csv'])
                run(out, cmd, h+'.csv')
            receipt['predictions'][step] = digests(out)
        inputs(split)
        receipt['wall_s'] = time.perf_counter() - start
        save(folder/'inference.json', receipt)
        print('PREDICTED', arm, seed, receipt['wall_s'], flush=True)


if __name__ == '__main__':
    main()
