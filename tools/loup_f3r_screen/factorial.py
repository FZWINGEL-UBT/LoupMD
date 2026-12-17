#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Bounded architecture × OMat sampling diagnostic. No development, lock or acquisition rows."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256 as digest
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import re
import shlex
import subprocess

import numpy as np

import pilot_b0
import report
from screen import BASE, HEADS, ROOT, digests, fields, run, save, sha256

REFERENCE = ROOT / 'docs/loup_f3r/screen_start32.json'
START = json.loads(REFERENCE.read_text())
ARMS = ('B0', 'R1', 'R6')
CELLS = ('prefix', 'random', 'stratified')
DRIVER = START['matpes_final_sensitivity']['driver_sha256']
OMAT = 'loup-f-million/data/smoke-omat24.xyz'


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Row:
    index: int
    parent: str
    n: int
    species: frozenset
    rms: float
    offset: int
    size: int


def candidates(source, template, held):
    sizes = {len(a) for a in template}
    support = set().union(*(a.get_chemical_symbols() for a in template))
    blocked = {a.info['sid'].split('_')[0] for a in held}
    require(len(blocked) == 16, 'Expected 16 distinct held-out OMat parents')
    pool = {}
    with source.open('rb') as f:
        for i in range(8526):
            offset = f.tell()
            n = int(f.readline())
            header = f.readline().decode()
            parent = re.search(r' sid=([^_]+)_', header)[1]
            weight = re.search(r' weight=(\S+)', header)
            require(' source=dft ' in header and 'Properties=species:S:1:pos:R:3:forces:R:3 ' in header,
                    f'Wrong DFT schema at {i}')
            atoms = [f.readline().split() for _ in range(n)]
            if parent in blocked or n not in sizes or (weight and float(weight[1]) != 1.):
                continue
            elements = frozenset(a[0].decode() for a in atoms)
            if elements <= support:
                rms = math.sqrt(math.fsum(float(x)**2 for a in atoms for x in a[4:7]) / (3*n))
                require(parent not in pool and math.isfinite(rms), f'Duplicate or invalid {parent}')
                pool[parent] = Row(i, parent, n, elements, rms, offset, f.tell() - offset)
        require(not f.read(), 'Unexpected additional OMat records')
    return pool


def priority(tag, key):
    return digest(f'42:{tag}:{key}'.encode()).digest()


def select(by_size, slots, strata, balanced):
    # Within each size, take a simple random sample or cycle equally through
    # nonempty chemistry × force strata. Same within-bin priorities in both.
    queues = {}
    for n, count in Counter(slots).items():
        rows = by_size[n]
        if balanced:
            groups = defaultdict(list)
            for row in rows:
                groups[strata[row]].append(row)
            order = sorted(groups, key=lambda group: priority(f'bin{n}', group))
            rows = [groups[g][i] for i in range(count) for g in order if i < len(groups[g])]
        queues[n] = iter(sorted(rows[:count], key=lambda row: priority('slot', row.parent)))
    return [next(queues[n]) for n in slots]


def design(cache, start, out):
    ref = start / 'split'
    require(digests(ref) == START['inputs'], 'Need the original four start32 files')
    source = cache / OMAT
    report.be.models.require_hash(source, BASE['smoke_only'][OMAT])
    template = report.labels(ref / 'train-omat24.xyz')
    held = report.labels(ref / 'valid-omat24.xyz')
    pool = candidates(source, template, held)
    prefix = [pool[a.info['sid'].split('_')[0]] for a in template]
    slots = list(map(len, template))
    require(len(slots) == 256 and sum(slots) == 3629, 'Wrong OMat exposure')
    support = set().union(*(r.species for r in prefix))
    freq = Counter(e for r in pool.values() for e in r.species)
    strata = {}
    groups = defaultdict(list)
    for r in sorted(pool.values(), key=lambda row: priority('draw', row.parent)):
        chemistry = 'rare' if min(freq[e] for e in r.species) <= .03 * len(pool) else 'common'
        band = 'low' if r.rms < 1 else 'mid' if r.rms < 2 else 'high'
        strata[r] = f'{chemistry}-{band}'
        groups[r.n].append(r)
    rows = dict(prefix=prefix, random=select(groups, slots, strata, False),
                stratified=select(groups, slots, strata, True))
    # Keep every shared frame in the very same optimizer step and slot.
    # Only replace the differing frames, each with a frame of the same size.
    random_set, balanced_set = set(rows['random']), set(rows['stratified'])
    replacements = defaultdict(list)
    for row in rows['stratified']:
        if row not in random_set:
            replacements[row.n].append(row)
    rows['stratified'] = [r if r in balanced_set else replacements[r.n].pop() for r in rows['random']]
    plan = dict(mode='TRAIN smoke only; not a rank or qualification', md=START['md'], gym=START['gym'],
                reference_sha256=sha256(REFERENCE), source_sha256=BASE['smoke_only'][OMAT],
                eligible=len(pool), eligible_counts=Counter(strata.values()),
                strata='<=3% frame prevalence for any species; force component RMS bins <1, [1,2), >=2 eV/A',
                size_counts=Counter(slots), order_sha256=digest(bytes(slots)).hexdigest(), cells={},
                draw=START['arms']['B0']['draw_hash'], updates=32, frames=512, atoms=7013, seed=42, draw_seed=42,
                fixed_omat_slots=sum(a == b for a, b in zip(rows['random'], rows['stratified'], strict=True)),
                parent_overlap={f'{a}:{b}': len(set(rows[a]) & set(rows[b])) for a, b in combinations(CELLS, 2)})
    matpes = [report.labels(ref / f'{part}-matpes.xyz') for part in ('train', 'valid')]
    for key in ('matpes_id', 'mp_id'):
        x, y = [{a.info[key] for a in split} for split in matpes]
        require(x.isdisjoint(y), f'MatPES {key} overlap')
    for name, chosen in rows.items():
        require(len(set(chosen)) == 256 and [r.n for r in chosen] == slots, f'{name}: invalid draw')
        require(set().union(*(r.species for r in chosen)) == support, f'{name}: changed OMat species support')
        split = out / name / 'split'
        split.mkdir(parents=True)
        for path in ref.iterdir():
            if path.name != 'train-omat24.xyz':
                (split / path.name).symlink_to(path)
        with source.open('rb') as src, (split / 'train-omat24.xyz').open('xb') as target:
            for r in chosen:
                src.seek(r.offset)
                target.write(src.read(r.size))
        hashes = digests(split)
        if name == 'prefix':
            require(hashes == START['inputs'], 'Reconstructed prefix differs')
        plan['cells'][name] = dict(inputs=hashes, counts=Counter(strata[r] for r in chosen),
                                   rows=[r.index for r in chosen], species=len(support))
    save(out / 'design.json', plan)
    return plan


def commands(cache, start, folder, arm, driver):
    split = folder.parent / 'split'
    # Use the pinned actual invocation, replacing only filesystem paths and arm.
    recipe = shlex.split(START['commands']['B0' if arm == 'B0' else 'R1'])
    args = [s.replace(START['root'], str(start)).replace(str(start / 'split'), str(split)) for s in recipe]
    if arm == 'B0':
        idx = args.index('--head-weight')
        old = pilot_b0.commands(cache, split, args[1:idx])
        old['train'].remove('--skip-train-eval')
        require(old['train'] == args, 'B0 recipe differs from archived command')
        return args, old['forces']
    args[args.index('--arm') + 1] = arm
    return args, {h: [str(driver), '--mode', 'forces', '--precision', 'fp32', '--ckpt', 'final.f3r',
                      '--head', h, '--xyz', str(split / f'valid-{h}.xyz')] for h in HEADS}


def validate(text, arm):
    draw, = fields(text, 'Draw')
    work, = fields(text, 'Work')
    require(draw == {'epoch': '1', 'hash': START['arms'][arm]['draw_hash']} and
            [int(work[k]) for k in ('epoch', 'updates', 'structures', 'atoms')] == [1, 32, 512, 7013],
            f'{arm}: mismatched exposure')
    if arm == 'B0':
        require(all(s in text for s in ('train=512 valid=32 test=0', '[SOAP] centered projected variance',
                                        '[Checkpoint] Saved final.loupf [OK]')), 'Incomplete legacy fit')
        rows = re.findall(r'Valid Head\[(\w+)\]: E=\S+ meV/at\s+F=(\S+) meV/A\s+S=\S+ meV/A\^3 \(nE=16\)', text)
        require([h for h, _ in rows] == list(HEADS)*2, 'Incomplete B0 validation')
        rmse = {h: float(f) for h, f in rows}
        return dict(train_s=float(work['train_s']), edges=[int(work[k]) for k in ('s1_edges', 's2_edges')]), rmse
    cfg, = fields(text, 'Config')
    model, = fields(text, 'Model')
    require(cfg['arm'] == arm and cfg['narrow'] == '0' and int(model['params']) == START['arms'][arm]['params']
            and cfg['seed'] == cfg['draw_seed'] == '42' and cfg['microbatch'] == cfg['batch'] == '16'
            and work['complete'] == '1' and float(work['lr']) == .0001 and math.isfinite(float(work['loss']))
            and '[EMA] updates=32 path=final.f3r' in text, f'{arm}: incomplete or wrong fit')
    final = [r for r in fields(text, 'Valid') if r['epoch'] == '1']
    require([r['head'] for r in final] == list(HEADS), f'{arm}: missing validation')
    scores = {r['head']: float(r['F']) for r in final}
    timing, = fields(text, 'Timing')
    return dict(train_s=float(timing['train_seconds']), edges=int(work['edges']), supervision=cfg['supervision']), scores


def force_metrics(path, frames, logged, arm):
    panel = report.pilot_panel(frames)
    error = 1000 * (report.paired.load(path, panel) - panel.ref)
    def score(arr):
        return dict(rmse=float(np.sqrt(np.mean(arr**2))), mae=float(np.mean(np.abs(arr))))
    result = score(error)
    require(abs(result['rmse'] - logged) <= (.005 if arm == 'B0' else .001), f'{path}: wrong final EMA')
    if path.stem == 'matpes':
        key = START['matpes_final_sensitivity']
        idx = key['index']
        require(frames[idx].info['matpes_id'] == key['matpes_id'], 'Known MatPES frame moved')
        squares = np.bincount(panel.frame, (error**2).sum(axis=1))
        result.update(hf_share=float(squares[idx]/squares.sum()), largest=int(squares.argmax()),
                      without_hf=score(error[panel.frame != idx]))
    return result


def contrasts(results):
    # Component metrics, never per-frame averages. Positive change is worse.
    table = {}
    for key in (*HEADS, 'matpes_without_hf'):
        def values(cell, arm):
            row = results[cell][arm][key.split('_')[0]]
            return row['without_hf'] if key.endswith('_without_hf') else row
        changes = {a: {metric: values('stratified', a)[metric] - values('random', a)[metric]
                       for metric in ('rmse', 'mae')} for a in ARMS}
        interaction = {a: {k: v - changes['B0'][k] for k, v in changes[a].items()} for a in ARMS[1:]}
        table[key] = dict(stratified_minus_random=changes, change_minus_B0=interaction)
    return table


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path, help='root of archived Gate 1 and TRAIN smoke data')
    cli.add_argument('start32', type=Path, help='preserved original fits, split and f3r_train')
    cli.add_argument('output', type=Path, help='new workspace')
    cli.add_argument('--md', required=True, type=Path, help='same ce0b950 driver as start32')
    opt = cli.parse_args()
    cache, start, out, driver = (p.resolve() for p in (opt.cache, opt.start32, opt.output, opt.md))
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                                  text=True).strip()
    require(platform.node() == START['host'] and gpu == START['gpu'], 'Wrong GPU/host for prefix reuse')
    report.be.models.require_hash(start / 'f3r_train', START['trainer'])
    report.be.models.require_hash(driver, DRIVER)
    out.mkdir()
    plan = design(cache, start, out)
    results = {c: {} for c in CELLS}
    valid = {h: report.labels(start / 'split' / f'valid-{h}.xyz') for h in HEADS}
    # Reverse data order in the middle block. Re-evaluate prefix without refitting.
    for arm in ARMS:
        order = ('prefix', 'stratified', 'random') if arm == 'R1' else CELLS
        for cell in order:
            folder = out / cell / arm
            folder.mkdir()
            split = folder.parent / 'split'
            expected = plan['cells'][cell]['inputs']
            require(digests(split) == expected, f'{cell}: changed data')
            train, predict = commands(cache, start, folder, arm, driver)
            model = 'final.loupf' if arm == 'B0' else 'final.f3r'
            if cell == 'prefix':
                for name in (model, 'train.log'):
                    file = start / arm / name
                    report.be.models.require_hash(file, START['arms'][arm]['digests'][name])
                    (folder / name).symlink_to(file)
            else:
                run(folder, train, 'train.log')
            detail, scores = validate((folder / 'train.log').read_text(), arm)
            checkpoint = sha256(folder / model)
            save(folder / 'commands.json', dict(train=None if cell == 'prefix' else train, predict=predict))
            for head in HEADS:
                name = head + '.csv'
                run(folder, predict[head], name)
                detail[head] = force_metrics(folder / name, valid[head], scores[head], arm)
            require(checkpoint == sha256(folder / model) and digests(split) == expected, 'Changed checkpoint or split')
            detail['hashes'] = digests(folder)
            save(folder / 'metrics.json', detail)
            results[cell][arm] = detail
            print(cell, arm, detail['matpes'], detail['omat24'], flush=True)
    for row in results.values():
        require(row['R1']['supervision'] == row['R6']['supervision'] and row['R1']['edges'] == row['R6']['edges'],
                'Training labels or interaction counts differ across F3R arms')
    summary = dict(host=platform.node(), gpu=gpu, root=str(out), start32=str(start), driver=str(driver),
                   design=plan, results=results, differences=contrasts(results),
                   units='Final EMA force components, meV/A. Positive deltas worse. Omission only for sensitivity.')
    save(out / 'summary.json', summary)
    print(json.dumps(summary['differences']), flush=True)


if __name__ == '__main__':
    main()
