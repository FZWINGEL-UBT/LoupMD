#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Run the frozen F3R development comparison, a tiny native pilot, or CPU historical replay."""

import argparse
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys

import ase
import numpy as np

import report
from report import ARMS, BASE, HEADS, MANIFEST, ROOT, SEEDS, sha256

FREEZE = ROOT / 'tools/loup_f3r_data/freeze.py'
PILOT_VALID = {'matpes': (182, 223), 'omat24': (58, 89)}
# CPU --draw-only on the byte slices below, before any candidate fit.
PILOT_DRAWS = ['e91bc43e6744fe2f', '0d979375cb1b0a7b']
PILOT_SUPERVISION = '84c7055b04f29731'
POLICY = ['--lr', '.003', '--lr-final', '.0001', '--ema', '.98', '--soap-refresh', '32',
          '--soap-center', '--wE', '1', '--wF', '20', '--wS', '100', '--force-sites', '12']


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def freeze(*args):
    return json.loads(subprocess.check_output([sys.executable, '-B', FREEZE, *args]))


def pilot_split(cache, out):
    """Byte slices, not ASE rewrites. Disjoint frame IDs; validation species seen in train."""
    train, valid = [], []
    for head in HEADS:
        name = f'loup-f-million/data/smoke-{head}.xyz'
        source = cache / name
        report.be.models.require_hash(source, BASE['smoke_only'][name])
        x, y = out / f'train-{head}.xyz', out / f'valid-{head}.xyz'
        held = PILOT_VALID[head]
        with source.open('rb') as f, x.open('xb') as tx, y.open('xb') as vy:
            for i in range(max(held) + 1):
                n = f.readline()
                dest = tx if i < 8 else vy if i in held else None
                if dest:
                    dest.write(n)
                for _ in range(int(n) + 1):
                    line = f.readline()
                    if dest:
                        dest.write(line)
        train.extend(['--train-head', f'{head}={x}'])
        valid.extend(['--valid-head', f'{head}={y}'])
    return [*train, *valid, '--batch', '4', '--epoch-samples', '16', '--epochs', '2']


def fields(log, tag):
    return [dict(t.split('=', 1) for t in line.split()[1:] if '=' in t)
            for line in log.splitlines() if line.startswith(f'[{tag}] ')]


def audit_training(path, arm, seed, pilot):
    log = path.read_text()
    cfg, = fields(log, 'Config')
    epochs, batch, micro, samples = (2, 4, 2, 16) if pilot else (12, 256, 16, 1048576)
    expected = dict(seed=seed, draw_seed=seed, narrow=int(pilot), epochs=epochs, batch=batch,
                    microbatch=micro, lr=.003, lr_final=.0001, ema=.98, soap_refresh=32,
                    soap_center=1, wE=1, wF=20, wS=100, force_sites=12)
    if (cfg['arm'] != arm or not re.fullmatch('[0-9a-f]{16}', cfg['supervision'])
            or any(float(cfg[k]) != v for k, v in expected.items())):
        raise ValueError(f'{path}: wrong arm, seed, capacity, supervision or optimization policy')
    model, = fields(log, 'Model')
    soap, = fields(log, 'SOAP')
    if (model['heads'] != '2' or int(model['params']) <= 0 or soap['parameters'] != model['params']
            or int(soap['two_sided']) <= 0 or float(soap['beta']) != .995 or float(soap['clip']) != 1):
        raise ValueError(f'{path}: wrong head count or optimizer')
    if not pilot:
        freeze('exposure', str(seed), path)
    work, draws = fields(log, 'Work'), fields(log, 'Draw')
    if pilot and (cfg['supervision'] != PILOT_SUPERVISION or [d['hash'] for d in draws] != PILOT_DRAWS):
        raise ValueError(f'{path}: wrong pilot labels or draws')
    for i, w, d in zip(range(1, epochs + 1), work, draws, strict=True):
        # Both policies are past the 5% warm-up at every epoch boundary.
        rate = .0001 + .0029 * .5 * (1 + math.cos(math.pi * i / epochs))
        if (int(w['epoch']) != i or int(d['epoch']) != i or not re.fullmatch('[0-9a-f]{16}', d['hash'])
                or int(w['structures']) != samples * i or int(w['updates']) != samples * i // batch
                or w['complete'] != '1' or not math.isclose(float(w['lr']), rate, rel_tol=1e-9)
                or not math.isfinite(float(w['loss'])) or int(w['edges']) <= 0
                or (pilot and int(w['atoms']) != 202 * i)):
            raise ValueError(f'{path}: inconsistent exposure at epoch {i}')
    checks = fields(log, 'Valid')
    if len(checks) != (epochs + 1) * len(HEADS):
        raise ValueError(f'{path}: wrong number of validation records')
    for i in range(epochs + 1):
        for h in HEADS:
            row, = [r for r in checks if int(r['epoch']) == i and r['head'] == h]
            n = 2 if pilot else 512
            if (int(row['nE']) != n or int(row['nF']) <= 0 or int(row['nS']) != 6 * n
                    or not all(0 <= float(row[k]) < math.inf for k in 'EFS')):
                raise ValueError(f'{path}: invalid validation RMSE')
    ema, = fields(log, 'EMA')
    if int(ema['updates']) != epochs * samples // batch or ema['path'] != 'final.f3r':
        raise ValueError(f'{path}: missing final EMA')
    return dict(supervision=cfg['supervision'], draws=[d['hash'] for d in draws],
                work=[{k: int(w[k]) for k in ('updates', 'structures', 'atoms', 'edges')} for w in work])


def run(folder, command, output):
    print(folder.name, *command, flush=True)
    with (folder / output).open('xb') as stdout, (folder / (output + '.stderr')).open('xb') as stderr:
        subprocess.run(command, cwd=folder, stdout=stdout, stderr=stderr, check=True)


def numerical(folder, check, arm, pilot, head=None, xyz=None):
    if head is None:
        label = 'narrow' if pilot else 'full'
        args = ['--variant', arm[1]] + ([] if pilot else ['--full'])
        token = f'{arm} {label} numerical smoke only (initialized parameters)'
        name = f'smoke-{arm}.log'
    else:
        args = ['--checkpoint', 'final.f3r', '--head', head]
        if xyz:
            args += ['--xyz', str(xyz), '--frame', '0']
        shape = ('width=8 rank=2 widths=8,4,4,3,2 chemical=8' if pilot else
                 'width=256 rank=24 widths=256,96,64,32,24 chemical=128')
        token = f'checkpoint=final.f3r {arm} head={head} {shape} cutoff=6'
        name = f'check-{head}-{"geometry" if xyz else "synthetic"}.log'
    if check:
        run(folder, [check, *args], name)
    lines = (folder / name).read_text().splitlines()
    if token not in lines or lines[-1] != 'F3R numerical checks PASS':
        raise ValueError(f'{folder / name}: missing numerical proof or wrong model')


def digests(folder):
    return {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


def hardware(seed):
    control, = [r for r in report.ledger('selection') if r['arm'] == BASE['arm'] and int(r['seed']) == seed]
    return control['gpu'].split(' (')[0]


def score(cache, root):
    """Join independently launched hardware-matched seed shards. No subset selection."""
    paths, metrics = ({arm: [] for arm in ARMS} for _ in range(2))
    for seed in SEEDS:
        if not (root / f'seed-{seed}' / 'summary.json').is_file():
            raise ValueError(f'Missing completed full seed {seed}')
    frames = {h: report.labels(cache / BASE['development'] / f'{h}.xyz') for h in HEADS}
    data = freeze('args', cache)
    inputs = {h: sha256(cache / BASE['development'] / f'{h}.xyz') for h in HEADS}
    common = set()
    checkpoints = set()
    shards = {}
    for seed in SEEDS:
        folder = root / f'seed-{seed}'
        summary = json.loads((folder / 'summary.json').read_text())
        plan = summary['plan']
        proof = folder / 'receipts.json'
        if (summary['mode'] != 'full' or plan['mode'] != 'full' or plan['seeds'] != [seed]
                or plan['arms'] != list(ARMS) or plan['manifest'] != sha256(MANIFEST)
                or plan['evaluation'] != inputs or plan['inputs'] != data or plan['precision'] != 'fp32'
                or plan['gpu'].split(',')[0] != hardware(seed)
                or sha256(proof) != summary['receipts_sha256']):
            raise ValueError(f'{folder}: wrong protocol, device, inputs or proof')
        receipts = json.loads(proof.read_text())
        for name, digest in receipts['inputs'].items():
            report.be.models.require_hash(folder / name, digest)
        if json.loads((folder / 'plan.json').read_text()) != plan:
            raise ValueError(f'{folder}: plan changed')
        curve = [r for r in report.ledger('curves') if r['arm'] == BASE['arm'] and int(r['seed']) == seed][-1]
        shards[seed] = dict(gpu=plan['gpu'], summary_sha256=sha256(folder / 'summary.json'),
                            B0_edges={k: int(curve[k]) for k in ('s1_edges', 's2_edges', 'tail_edges')},
                            F3R_work=summary['exposure'][str(seed)]['work'][-1])
        for arm in ARMS:
            numerical(folder, None, arm, False)
            fit = folder / f'{arm}-{seed}'
            if digests(fit) != receipts['fits'][fit.name]:
                raise ValueError(f'{fit}: changed fit files')
            checkpoint = receipts['fits'][fit.name]['final.f3r']
            if checkpoint in checkpoints:
                raise ValueError(f'{fit}: reused checkpoint')
            checkpoints.add(checkpoint)
            evidence = audit_training(fit / 'train.log', arm, seed, False)
            if evidence != summary['exposure'][str(seed)]:
                raise ValueError(f'{fit}: different exposure from paired arms')
            common.add((plan['md_rev'], plan['gym_rev'], evidence['supervision']))
            for h in HEADS:
                numerical(fit, None, arm, False, h)
                numerical(fit, None, arm, False, h, cache / BASE['development'] / f'{h}.xyz')
            metrics[arm].append({h: report.properties(fit / f'{h}_frames.csv', frames[h]) for h in HEADS})
            paths[arm].append(fit)
    if len(common) != 1:
        raise ValueError('Different source revisions or supervision across seeds')
    return dict(shards=shards, development=report.compare(cache, root / 'paired', paths, metrics))


def execute(args):
    out, cache = args.out, args.cache
    pilot = args.mode == 'pilot'
    bins = {key: str(path.resolve(strict=True)) for key, path in
            [('train', args.trainer), ('md', args.native / 'loup_f3r_md'), ('check', args.native / 'check')]}
    hashes = {key: sha256(Path(path)) for key, path in bins.items()}
    seeds = [SEEDS[0] if pilot else args.seed]
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version',
                                   '--format=csv,noheader'], text=True).strip()
    if not pilot and (len(gpu.splitlines()) != 1 or gpu.split(',')[0] != hardware(args.seed)):
        raise ValueError(f'Seed {args.seed} requires the B0 device class: {hardware(args.seed)}')
    if pilot:
        data = pilot_split(cache, out)
        xyz = {h: out / f'valid-{h}.xyz' for h in HEADS}
    else:
        save(out / 'references.json', freeze('replay', cache))
        data = freeze('args', cache)
        xyz = {h: cache / BASE['development'] / f'{h}.xyz' for h in HEADS}
    if pilot:
        frames = {h: report.labels(file) for h, file in xyz.items()}
    plan = dict(mode=args.mode, protocol='tiny-smoke-only' if pilot else BASE['protocol'],
                manifest=sha256(MANIFEST), md_rev=args.md_rev, gym_rev=args.gym_rev,
                host=platform.node(), gpu=gpu, precision='fp32', tools=bins, binaries_sha256=hashes,
                python=platform.python_version(), numpy=np.__version__, ase=ase.__version__,
                arms=ARMS, seeds=seeds, inputs=data, evaluation={h: sha256(x) for h, x in xyz.items()})
    if pilot:
        plan['split'] = digests(out)
    save(out / 'plan.json', plan)
    for arm in ARMS:
        numerical(out, bins['check'], arm, pilot)

    metrics, receipts, exposure, models, reload_delta = {}, {}, {}, {}, {}
    checkpoints = set()
    for seed in seeds:
        for arm in ARMS:
            folder = out / f'{arm}-{seed}'
            folder.mkdir()
            train = [bins['train'], '--arm', arm, *(['--narrow'] if pilot else []), *data,
                     '--seed', str(seed), '--draw-seed', str(seed), '--microbatch', '2' if pilot else '16',
                     *POLICY, '--data-threads', '8', '--timing', '--save-ema', 'final.f3r']
            predict = {h: [bins['md'], '--mode', 'forces', '--ckpt', 'final.f3r', '--head', h,
                           '--precision', 'fp32', '--xyz', str(x), '--properties', f'{h}_frames.csv']
                       for h, x in xyz.items()}
            save(folder / 'commands.json', dict(train=train, predict=predict))
            run(folder, train, 'train.log')
            evidence = audit_training(folder / 'train.log', arm, seed, pilot)
            if exposure.setdefault(seed, evidence) != evidence:
                raise ValueError(f'{folder}: supervision, draws or work mismatch')
            log = (folder / 'train.log').read_text()
            models[arm], = fields(log, 'Model')
            checkpoint = sha256(folder / 'final.f3r')
            if checkpoint in checkpoints:
                raise ValueError(f'{folder}: duplicate checkpoint')
            checkpoints.add(checkpoint)
            for h in HEADS:
                numerical(folder, bins['check'], arm, pilot, h)
                numerical(folder, bins['check'], arm, pilot, h, xyz[h])
            scores = {}
            if pilot:
                reload_delta[arm] = {}
            for h in HEADS:
                run(folder, predict[h], f'{h}.csv')
                if pilot:
                    scores[h] = report.pilot_scores(folder, h, frames[h])
                    final, = [r for r in fields(log, 'Valid') if r['epoch'] == '2' and r['head'] == h]
                    # Same tiny split through two independent consumers of the EMA.
                    delta = {k: scores[h][k] - float(final[k]) for k in 'EFS'}
                    reload_delta[arm][h] = delta
                    for k, tol in [('E', .01), ('F', .01), ('S', .0001)]:
                        if abs(delta[k]) > tol:
                            raise ValueError(f'{folder}: reloaded EMA disagrees on {h} {k}')
            receipts[folder.name] = digests(folder)
            if receipts[folder.name]['final.f3r'] != checkpoint:
                raise ValueError(f'{folder}: checkpoint changed during evaluation')
            if pilot:
                metrics[arm] = scores
    if ({key: sha256(Path(path)) for key, path in bins.items()} != hashes
            or {h: sha256(x) for h, x in xyz.items()} != plan['evaluation']
            or any(digests(out / name) != items for name, items in receipts.items())):
        raise ValueError('Native binary, evaluation input or fit changed during experiment')
    inputs = digests(out)
    save(out / 'receipts.json', dict(inputs=inputs, fits=receipts))
    result = dict(plan=plan, receipts_sha256=sha256(out / 'receipts.json'), exposure=exposure, models=models)
    if pilot:
        result['tiny_validation_RMSE_milli'] = metrics
        result['reloaded_minus_trainer_milli'] = reload_delta
        result['final_ema_sha256'] = {name: proof['final.f3r'] for name, proof in receipts.items()}
        result['numerical_pass_sha256'] = {
            **{name: sha for name, sha in inputs.items() if name.startswith('smoke-') and name.endswith('.log')},
            **{f'{fit}/{name}': sha for fit, proof in receipts.items() for name, sha in proof.items()
               if name.startswith('check-') and name.endswith('.log')}}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for mode in ('history', 'pilot', 'full', 'score'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('cache', type=Path)
        cmd.add_argument('out', type=Path, help='experiment root (fresh for pilot/history)')
        if mode == 'full':
            cmd.add_argument('--seed', type=int, required=True, choices=SEEDS)
        if mode in ('pilot', 'full'):
            cmd.add_argument('--trainer', type=Path, required=True, help='LoupGYM f3r_train binary')
            cmd.add_argument('--native', type=Path, required=True, help='directory with loup_f3r_md and check')
            for repo in ('md', 'gym'):
                cmd.add_argument(f'--{repo}-rev', required=True, help='source revision used to build')
    args = cli.parse_args()
    args.cache = args.cache.resolve(strict=True)
    args.out = args.out.resolve()
    if args.mode == 'full':
        args.out /= f'seed-{args.seed}'
    if args.mode != 'score':
        args.out.mkdir(parents=True)
    if args.mode == 'history':
        result = dict(historical_V35_only=report.replay(args.cache, args.out / 'paired'))
    elif args.mode == 'score':
        result = score(args.cache, args.out)
    else:
        result = execute(args)
    result.update(mode=args.mode, research_qualification='not established',
                  small_cell_physics='not assessed', production_qualification='not assessed')
    save(args.out / 'summary.json', result)
    print(args.out / 'summary.json')


if __name__ == '__main__':
    main()
