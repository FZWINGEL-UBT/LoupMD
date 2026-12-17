#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Pin B0 and reproduce development masks, draws and cached reference scores. CPU only."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/loup_f'
SPEC = ROOT / 'docs/loup_f3r/BASELINES.json'
PLAN = json.loads(SPEC.read_text())
GATE = ROOT / 'tools/loup_f_gate1'
sys.path.insert(0, str(GATE))
import prepare_million as million

HEADS = ('matpes', 'omat24')
MASKS = {
    'general': ('omat24', 'general', 'all'),
    'rare': ('omat24', 'contact', 'heavy_rare_high'),
    'low': ('matpes', 'low_force', 'low'),
    'validation_low': ('matpes', 'low_force', 'validation_low'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with (DOC / name).open(newline='') as f:
        return list(csv.DictReader(f))


def check_files(base, pins):
    for name, digest in pins.items():
        million.require_hash(base / name, digest)


def training_blocks():
    pins = PLAN['docs_sha256']
    purge = json.loads(million.load('holdout_purge.json', pins['holdout_purge.json']))
    growth = json.loads(million.load('growth.json', pins['growth.json']))
    extra = 'bp100/matpes.xyz'
    blocks = dict(purge['inputs'], bp100={
        'frames': purge['inputs']['matpes_million']['frames'] + purge['inputs']['matpes_targeted']['frames']
                  - purge['plans']['bp100']['drop_frames'],
        'xyz': {'path': f"{PLAN['purge']}/{extra}", 'sha256': purge['outputs'][extra]},
    }, growth_random={
        'frames': growth['matched_slots'],
        'xyz': {'path': f"{PLAN['growth']}/random/omat24.xyz", 'sha256': growth['random']['sha256']['omat24.xyz']},
    })
    order = [blocks[name] for name in PLAN['training_order']]
    q = PLAN['exposure']
    require(len(order) == 6 and len({b['xyz']['sha256'] for b in order}) == 6
            and order[0]['frames'] == q['matpes_base'] and sum(b['frames'] for b in order) == q['available']
            and sum(b['frames'] for b in order[-3:]) == q['omat24_protected']
            and sum(q[k] for k in ('matpes_base', 'matpes_low', 'omat24_ordinary', 'omat24_protected')) == q['per_epoch']
            and q['per_epoch'] % q['batch'] == 0, 'inconsistent training split or draw quotas')
    return order


def arguments(root, smoke):
    q = PLAN['exposure']
    blocks = training_blocks()
    train = PLAN['smoke_only'] if smoke else {b['xyz']['path']: b['xyz']['sha256'] for b in blocks}
    check_files(root, train | PLAN['validation'])
    args = []
    for flag, files in [('--train-head', train), ('--valid-head', PLAN['validation'])]:
        for i, name in enumerate(files):
            head = 'omat24' if i else 'matpes'
            require(head in name, f'{name}: inconsistent head order')
            args.extend([flag, f'{head}={root/name}'])
    if not smoke:
        args.extend(['--epoch-samples', str(q['per_epoch']), '--balance-low', f"matpes={q['matpes_low']}",
                     '--protect-tail', f"omat24={q['omat24_protected']}", '--batch', str(q['batch']),
                     '--epochs', str(q['epochs'])])
    return args


def exposure(seed, log):
    q = PLAN['exposure']
    check_files(DOC, {n: PLAN['docs_sha256'][n] for n in ('cross117_curves.csv', 'cross117_selection.csv')})
    def fit(name):
        return [r for r in rows(name) if r['arm'] == PLAN['arm'] and r['seed'] == str(seed)]
    selection, = fit('cross117_selection.csv')
    curves = fit('cross117_curves.csv')
    lines = log.read_text().splitlines()
    draws = [line for line in lines if line.startswith('[Draw]')]
    work = [dict(t.split('=', 1) for t in line.split()[1:] if '=' in t) for line in lines if line.startswith('[Work]')]
    balance = [line for line in lines if line.startswith('[Balance]')]
    require(balance == ['[Balance] low_head=matpes base=315282 eligible=132602 replay=65536 '
                        'tail_head=omat24 protected=229325 other=438433'], f'{log}: unmatched quotas')
    require(len(curves) == q['epochs'], 'missing B0 epochs')
    for epoch, (ref, draw, record) in enumerate(zip(curves, draws, work, strict=True), 1):
        require(draw == f"[Draw] epoch={epoch} hash={ref['draw']}" and int(ref['epoch']) == epoch
                and int(ref['updates']) * q['batch'] == int(ref['structures']) == epoch * q['per_epoch']
                and all(record.get(k) == ref[k] for k in ('epoch', 'updates', 'structures', 'atoms')),
                f'{log}: unmatched epoch {epoch} for seed {seed}')
    digest = hashlib.sha256(('\n'.join(draws) + '\n').encode()).hexdigest()
    require(digest == selection['draw_sha256'], f'{log}: draw hash mismatch')
    proof = {k: selection[k] for k in ('seed', 'draw_sha256', 'structures', 'updates', 'atoms')}
    # Native B0 has two lists; F3R reports a different list at a different cutoff.
    # Record actual cumulative work. Never use B0 edges to certify a sample stream.
    keys = ('edges',) if 'edges' in work[0] else ('s1_edges', 's2_edges', 'tail_edges')
    counts = {k: [int(row[k]) for row in work] for k in keys}
    for key, series in counts.items():
        require(series[0] >= (0 if key == 'tail_edges' else 1)
                and all(b >= a for a, b in zip(series, series[1:])), f'{log}: invalid {key} totals')
    proof['cumulative_edges'] = counts
    return proof


def catalogue():
    import benchmark_external as be
    check_files(DOC, PLAN['docs_sha256'] | be.TABLES)
    training_blocks()
    table = {}
    def collect(r, name):
        key = r['head'], r['stratum'], r['subset']
        if key not in MASKS.values():
            return
        k = name, r['support'], next(m for m, fields in MASKS.items() if fields == key)
        score = (int(r['frames']), int(r['atoms']), int(r['elements']), float(r['RMSE_meV_A']))
        require(table.setdefault(k, score) == score, f'conflicting scores for {k}')
    for r in rows('cross117_paired.csv'):
        collect(r, {'cubic': 'B0', 'variant': 'V35-adaptive'}[r['model']])
    for name in ('million_force.csv', 'dp_force.csv', 'dp_extended_force.csv', 'grace_force.csv', 'oam_force.csv'):
        for r in rows(name):
            if r['model'] in be.BASELINES or r['model'] in be.models.CHECKPOINTS:
                collect(r, r['model'])
    for model, target in PLAN['primary_rmse_meV_A'].items():
        require([round(table[model, 'full', k][-1], 2) for k in PLAN['primary_delta_max_meV_A']] == target,
                f'{model}: primary RMSE drift')
    for (model, support, mask), entry in table.items():
        require(entry[:3] == table['B0', support, mask][:3], f'{model}: mismatched sites')
    return table


def replay(root):
    import numpy as np
    import paired_screen as paired
    be = paired.be
    table = catalogue()
    check_files(root, PLAN['exclusion_only'] | PLAN['validation'] | PLAN['smoke_only'])
    check_files(root, {f"{PLAN['purge']}/manifest.json": PLAN['docs_sha256']['holdout_purge.json'],
                       f"{PLAN['growth']}/growth.json": PLAN['docs_sha256']['growth.json']})
    blind = be.table(DOC, 'long120_blind.csv')
    coverage = be.table(DOC, 'million_coverage.csv')
    panel = root / PLAN['development']
    panels = {h: be.Panel(panel / f'{h}.xyz', h, blind, coverage) for h in HEADS}
    be.baselines(DOC, panels)
    models = {(r['fit'], r['head']): r for r in rows('cross117_models.csv')}
    ref = PLAN['reference']
    fits = [root / path for path in PLAN['fits'].values()]
    archived = [r for r in rows('cross117_selection.csv') if r['arm'] == PLAN['arm']]
    proof = []
    for (seed, _), folder, r in zip(PLAN['fits'].items(), fits, archived, strict=True):
        require(seed == r['seed'] and folder.name == f"{PLAN['arm']}-{seed}", 'seed order mismatch')
        check_files(folder, {'train.log': r['log_sha256'], 'final.loupf': r['final_sha256']})
        proof.append(exposure(seed, folder / 'train.log'))
    scores = []
    for h, p in panels.items():
        errors = []
        for folder in [*fits, root / PLAN['reference_path']]:
            row = models[folder.name, h]
            path = folder / f'{h}.csv'
            expected = be.models.CHECKPOINTS[ref] if folder.name == ref else archived[fits.index(folder)]['final_sha256']
            require(row['model_sha256'] == expected, f'{folder}: wrong checkpoint')
            million.require_hash(path, row['force_sha256'])
            errors.append(paired.load(path, p) - p.ref)
        groups = [np.stack(errors[:-1]), errors[-1][None]]
        for mask, key in MASKS.items():
            if key[0] != h:
                continue
            for pop in ('full', 'common'):
                stats = list(paired.paired(p, (*key, pop), ['B0', ref], groups))
                for r in stats:
                    expected = table[r['model'], pop, mask]
                    require(tuple(r[k] for k in ('frames', 'atoms', 'elements')) == expected[:3]
                            and abs(r['RMSE_meV_A'] - expected[3]) < 1e-8, f'{pop}/{mask}: score drift')
                b0, ext = stats
                selected = p.masks[(*key, pop)][0]
                by_fit = 1000 * np.sqrt((groups[0][:, selected]**2).mean(axis=(1, 2)))
                scores.append(dict(mask=mask, support=pop, atoms=b0['atoms'], formulas=b0['formulas'],
                                   B0_by_seed=by_fit.tolist(), B0=b0['RMSE_meV_A'], reference=ext['RMSE_meV_A'],
                                   reference_minus_B0_formula95=[ext['lo95_RMSE'], ext['hi95_RMSE']]))
    return dict(protocol=PLAN['protocol'], reference=ref, exposure=proof, scores=scores,
                verified='archived fits, draws, development, validation, smoke, metadata; not full TRAIN bytes')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    sub.add_parser('catalogue')
    for operation in ('args', 'smoke', 'replay'):
        sub.add_parser(operation).add_argument('cache', type=Path)
    log = sub.add_parser('exposure')
    log.add_argument('seed', choices=PLAN['fits'])
    log.add_argument('log', type=Path)
    a = cli.parse_args()
    if a.operation == 'catalogue':
        out = csv.writer(sys.stdout, lineterminator='\n')
        out.writerow(['model', 'support', 'mask', 'frames', 'atoms', 'elements', 'RMSE_meV_A'])
        for key, value in sorted(catalogue().items()):
            out.writerow([*key, *value])
        return
    if a.operation == 'exposure':
        result = exposure(a.seed, a.log)
    elif a.operation == 'replay':
        result = replay(a.cache.resolve(strict=True))
    else:
        result = arguments(a.cache.resolve(strict=True), a.operation == 'smoke')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
