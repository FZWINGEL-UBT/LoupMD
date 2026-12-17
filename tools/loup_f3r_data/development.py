#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen B0 / V42 development curves. Only `predict` needs a guarded GPU."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

import numpy as np

from freeze import DOC, HEADS, MASKS, PLAN, ROOT, check_files, million, require
from joint_response import SPLIT
from joint_split import blocks, identity
import paired_screen as paired

sys.path.insert(0, str(ROOT/'tools/loup_f3r_screen'))
import pretrain
import report
from screen import save, sha256

be = paired.be
SEEDS = report.SEEDS
MILESTONES = {24:(1, 4, 8, 12, 16, 20, 24), 100:(1, 4, 8, 12, 16, 24, 40, 60, 80, 90, 100)}
E24_DIGEST = 'dc5ca8ef86e8518461e57d1ddd695b45193e8b37a09240d781ce352e986385a5'
ARMS = ('B0', 'P')
REPEAT = 'B0-repeat-42'
PAIRED = tuple(f'{a}-{s}' for s in SEEDS for a in ARMS)
VERSION = '27631295837f4ecd09a4d9ff91a757e8063f4026'
BINARIES = {
    '8.6':{
        'loup_f_forces':'abcf8c7f8a573a4accfcc4fe4f39b8e1134cc8af0198d1ac98cf2fac91de40a3',
        'loup_f_train':'08c585ca4ef28304665c26ce8417b8b806e09b620dda860e51546bb28e52ab7a',
    },
    '8.9':{
        'loup_f_forces':'cea942036a739314fb93c5e6c3aaf4d8a232eea68c454aca5cd733b589b8623e',
        'loup_f_train':'3e946d8aebd3634aa96934806bb8514fc8f1abf65e9fc41454c2ff0af6e736ef',
    },
}


def load(path):
    return json.loads(path.read_text())


def panels(cache):
    blind = be.table(DOC, 'long120_blind.csv')
    coverage = be.table(DOC, 'million_coverage.csv')
    path = cache/'loup-f3r-mature/slice1/split.json'
    million.require_hash(path, SPLIT)
    selected = load(path)['dev']
    result = {}
    for h in HEADS:
        p = be.Panel(cache/PLAN['development']/(h+'.xyz'), h, blind, coverage)
        result[h] = p
        for key, fields in MASKS.items():
            if fields[0] != h or key == 'low':
                continue
            full = p.masks[(*fields, 'full')][0]
            mask = np.zeros_like(full)
            start = np.r_[0, np.cumsum(p.length)]
            for r in selected[h]:
                if r['bucket'] != key:
                    continue
                i = r['frame']
                require(all(r[k] == p.rows[i][k] for k in ('uid','parent','reduced_formula')) and
                        r['atoms'] == p.length[i], 'Wrong sensitivity frame')
                require(r['sites'] == np.flatnonzero(full[start[i]:start[i+1]]).tolist(), 'Changed site mask')
                mask[start[i]:start[i+1]] = full[start[i]:start[i+1]]
            counts = len(np.unique(p.frame[mask])), int(mask.sum()), len(np.unique(p.z[mask]))
            p.masks[(*fields, 'retained')] = mask, counts
    return result


def audit(cache):
    """Use metadata only for the lock and reserve. No labels or new split."""
    check_files(cache, PLAN['exclusion_only'] | PLAN['validation'])
    dev = be.table(DOC, 'long120_blind.csv')
    files = {Path(p).name: report.rows(cache/p) for p in PLAN['exclusion_only'] if p.endswith('.csv')}
    files['development'] = dev
    fields = ('uid','parent','reduced_formula','raw_mic_sha256')
    ids = {k:[{r[f] for r in rows if r.get(f)} for f in fields] for k,rows in files.items()}
    require([len(v) for v in ids['development'][:3]] == [3584]*3, 'Unexpected DEV grouping')
    for k in ('records.csv','pool.csv'):
        require(not any(x & y for x,y in zip(ids[k], ids['development'])), 'DEV intersects holdout')
    valid = [identity(raw) for p in PLAN['validation'] for raw in blocks(cache/p)]
    valid_hits = [len(set(x) & y) for x,y in zip(zip(*valid), ids['development'])]
    seen = {key:[set() for _ in fields] for key in ids}
    keys = {(r['head'],r['source_zero_based']) for r in dev}
    pins = PLAN['docs_sha256']
    purge = json.loads(million.load('holdout_purge.json', pins['holdout_purge.json']))
    growth = json.loads(million.load('growth.json', pins['growth.json']))
    drop = cache/PLAN['purge']/'bp100/drop.csv'
    million.require_hash(drop, purge['outputs']['bp100/drop.csv'])
    removed = {(r['block'],r['frame']) for r in report.rows(drop)}
    sources = dict(purge['inputs'], growth_random={'csv':{
        'path':PLAN['growth']+'/random/omat24.csv', 'sha256':growth['random']['sha256']['omat24.csv']}})
    totals = {}
    for name in ['matpes_million','matpes_targeted',*PLAN['training_order'][1:]]:
        head = 'matpes' if name.startswith('matpes') else 'omat24'
        pin = sources[name]['csv']
        path = cache/pin['path']
        digest = hashlib.sha256()
        rows = hits = 0
        with path.open('rb') as f:
            def lines():
                for raw in f:
                    digest.update(raw)
                    yield raw.decode()
            reader = csv.reader(lines())
            header = next(reader)
            idx = [header.index(k) for k in fields]
            for i,r in enumerate(reader):
                require(i == int(r[0]) and r[1].startswith('train'), 'Unexpected TRAIN ledger')
                if (name, r[0]) in removed:
                    continue
                rows += 1
                require((head,r[1]+':'+r[2]) not in keys, 'Same TRAIN and DEV shard/key')
                hits += r[idx[2]] in ids['development'][2]
                for a, j in enumerate(idx):
                    for group, values in ids.items():
                        if r[j] in values[a]:
                            seen[group][a].add(r[j])
        require(digest.hexdigest() == pin['sha256'], path)
        totals[name] = dict(rows=rows, development_formula_rows=hits, ledger=pin['sha256'])
    require(sum(v['rows'] for v in totals.values()) == PLAN['exposure']['available'], 'Missing TRAIN rows')
    require(not any(seen['records.csv']) and not any(seen['certified.csv']) and
            not any(seen['development'][:2]) and not any(seen['pool.csv'][i] for i in (0,1,3)),
            'Unexpected leakage')
    p = panels(cache)
    populations = {}
    for h, panel in p.items():
        for (head, cat, mask, support), (selected, counts) in panel.masks.items():
            if support == 'common' or (head,cat,mask) not in MASKS.values():
                continue
            frames = np.unique(panel.frame[selected])
            rows = [panel.rows[i] for i in frames]
            populations[f'{cat}/{mask}/{support}'] = dict(frames=counts[0], sites=counts[1],
                formula_seen=sum(r['reduced_formula'] in seen['development'][2] for r in rows),
                upstream_train=sum(r['source_zero_based'].startswith('train') for r in rows))
    observed = [int(r['frame']) for r in dev if r['reduced_formula'] in seen['development'][2]]
    require(len(observed) == 281 and not any(r['head'] != 'matpes' and r['reduced_formula'] in
                                            seen['development'][2] for r in dev), 'Unexpected formula overlap')
    return dict(blocks=totals, overlaps={k:dict(zip(fields, map(len,v))) for k,v in seen.items()},
                available_geometry_hashes={k:len(v[3]) for k,v in ids.items()},
                validation_vs_DEV=dict(zip(fields,valid_hits)), populations=populations,
                matpes_seen_frames=observed,
                panel=be.XYZ, retained=SPLIT, tables=be.TABLES, exclusion_only=PLAN['exclusion_only'])


def fit(root, run, epochs):
    arm, s = run.rsplit('-', 1)
    folder = root/'runs'/run
    plan, receipt = [load(folder/f) for f in ('plan.json','fit.json')]
    files = receipt['files']
    check_files(folder, {k:files[k] for k in ('plan.json','train.log','command.json','final.loupf','epoch-0.loupf')})
    require((plan['md'], plan['source'], plan['seed'], plan['arm']) ==
            (VERSION, pretrain.SOURCE, int(s), arm) and plan['frozen'] == sha256(root/'frozen.json') and
            files[f'epoch-{epochs}.loupf'] == files['final.loupf'] == receipt['final'], 'Wrong fit provenance')
    return folder, receipt, pretrain.metrics(folder, arm, epochs)


def schedule(baseline, candidate):
    pretrain.compare(baseline, candidate)
    budget = baseline['curve'][-1]['train_s']
    attained = max((x for x in candidate['curve'] if x['train_s'] <= budget), key=lambda x:x['epoch'])
    return dict(epoch=attained['epoch'], seconds=attained['train_s'], budget=budget,
                terminal=candidate['curve'][-1]['train_s'])


def driver(root):
    device, sm = subprocess.check_output(
        ['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap','--format=csv,noheader'],
        text=True).strip().rsplit(', ', 1)
    source = root/'src86' if sm == '8.6' else root.parent/'loup-f3r-v42/native'
    tools = source/'tools/loup_f_gate1/bin'
    check_files(tools, BINARIES[sm])
    return tools, device, BINARIES[sm]


def mute(model, dest):
    """Write only a temporary V42 with zero EMA gains. All other bytes identical."""
    before = pretrain.payload(model, True)
    source = model.read_bytes()
    offset = len(source)-8*964
    require(np.any(before['amplitudes'][1]), 'Already muted')
    with dest.open('xb') as f:
        f.write(memoryview(source)[:offset])
        f.write(bytes(32))
        f.write(memoryview(source)[offset+32:])
    after = pretrain.payload(dest, True)
    data = dest.read_bytes()
    require(after['amplitudes'][1] == [0]*4 and data[:offset] == source[:offset] and
            data[offset+32:] == source[offset+32:], 'Non-gain change')
    return dict(original=before['amplitudes'][1], byte_offset=offset, muted=sha256(dest))


def predict(root, out, run, budget_only, epochs):
    folder, receipt, metrics = fit(root, run, epochs)
    panel = root.parent/PLAN['development']
    check_files(panel, {h+'.xyz':v for h,v in be.XYZ.items()})
    points = MILESTONES[epochs]
    if budget_only:
        require(run.startswith('P-'), 'Budget point applies to P only')
        epoch = schedule(fit(root, 'B0-'+run.split('-')[1], epochs)[2], metrics)['epoch']
        if epoch in points:
            return
        points = (epoch,)
    elif run == REPEAT:
        require(epochs == 24, 'The repeat belongs only to E24')
        points = (24,)
    elif epochs == 24 and run.startswith('P-'):
        points = (*points, 'mute')
    tools, device, binary = driver(root)
    for point in points:
        epoch = 24 if point == 'mute' else point
        name = f'epoch-{epoch}.loupf'
        model = folder/name
        digest = receipt['files'][name]
        million.require_hash(model, digest)
        dest = out/run/str(point)
        dest.mkdir(parents=True)
        record = dict(model=digest, epoch=epoch, train_s=metrics['curve'][epoch-1]['train_s'],
                      host=platform.node(), device=device, binaries=binary, files={})
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            ckpt = model
            if point == 'mute':
                ckpt = Path(tmp)/'mute.loupf'
                record['mute'] = mute(model, ckpt)
            commands = {h+'.csv':[tools/'loup_f_forces', ckpt, h, panel/(h+'.xyz')] for h in HEADS}
            if epochs == 100 or point == 24:
                commands['efs.log'] = [tools/'loup_f_train','--load-ckpt',ckpt,
                                        *[x for h in HEADS for x in ('--valid-head',f'{h}={panel}/{h}.xyz')]]
            for file, cmd in commands.items():
                with (dest/file).open('x') as stream:
                    subprocess.run(cmd, stdout=stream, cwd=dest, check=True)
                record['files'][file] = sha256(dest/file)
        million.require_hash(model, digest)
        save(dest/'inference.json', record)
        print(run, point, digest, flush=True)


def properties(path, forces, site):
    text = path.read_text()
    require('[Mode] --load-ckpt EVAL-ONLY' in text and '[Eval-Only] Valid @ loaded EMA:' in text and
            'Gate 1 Trainer EVAL OVERALL: PASS' in text and f'[S1] Site joint={int(site)}' in text and
            f'params={pretrain.N+964*site} | train=0 valid=3584 test=0' in text, 'Wrong EMA or evaluation panel')
    heads = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)', text)
    require([(r[0],int(r[4])) for r in heads] == [('matpes',512),('omat24',3072)]*2, 'Incomplete per-head EMA')
    result = {}
    for h,e,f,s,_ in heads[-2:]:
        actual = 1000*np.sqrt(np.mean(forces[h]**2))
        require(abs(float(f)-actual) < .0055 and np.isfinite([float(e),float(s)]).all(), 'Inconsistent E/F/S')
        result[h] = dict(E=float(e), F=actual, S=float(s))
    return result


def force_metrics(e):
    return dict(rmse=1000*np.sqrt(np.mean(e**2)), mae=1000*np.mean(abs(e)))


def read_point(out, run, point, folder, receipt, metrics, data, devices):
    dest = out/run/str(point)
    inference = dest/'inference.json'
    rec = load(inference)
    sm, = [k for k,v in BINARIES.items() if v == rec['binaries']]
    devices.add((rec['host'], rec['device'], sm))
    epoch = 24 if point == 'mute' else point
    ckpt = folder/f'epoch-{epoch}.loupf'
    million.require_hash(ckpt, receipt['files'][ckpt.name])
    require(rec['model'] == receipt['files'][ckpt.name] and rec['epoch'] == epoch and
            rec['train_s'] == metrics['curve'][epoch-1]['train_s'],
            'Prediction is for the wrong model, epoch, budget or executable')
    files = [h+'.csv' for h in HEADS]
    if len(metrics['curve']) == 100 or point == 24:
        files.append('efs.log')
    require(set(files) == set(rec['files']), 'Missing evaluation files')
    check_files(dest, rec['files'])
    errors = {}
    for h, p in data.items():
        path = dest/(h+'.csv')
        with path.open() as f:
            require(f.readline().strip() == '# zbl=2', path)
        errors[h] = paired.load(path,p)-p.ref
    row = dict(model=rec['model'], receipt=sha256(inference), train_s=rec['train_s'])
    if 'efs.log' in files:
        row['full'] = properties(dest/'efs.log', errors, run.startswith('P-'))
    if point == 'mute':
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            row['mute'] = mute(ckpt, Path(tmp)/'mute.loupf')
        require(row['mute'] == rec['mute'], 'Wrong gain intervention')
    row['masks'] = {name:force_metrics(errors[key[0]][data[key[0]].masks[(*key,'full')][0]])
                    for name,key in MASKS.items()}
    return row, errors


def contrast(panel, key, names, errors):
    """Group formulas, never individual atoms, and use matching seeds."""
    mask = panel.masks[key][0]
    x,y = [np.stack([e[key[0]] for e in group]) for group in errors]
    require(x.shape == y.shape, 'Missing paired predictions')
    a,b = paired.paired(panel, key, names, [x,y])
    values = []
    for u,v in zip(x[:,mask], y[:,mask], strict=True):
        before, after = force_metrics(u), force_metrics(v)
        values.append([after[k]-before[k] for k in ('rmse','mae')]+[force_metrics(v-u)['rmse']])
    # Each long120 formula has just one frame. Preserve the true site weight.
    ids, group = np.unique(panel.frame[mask],return_inverse=True)
    require(a['formulas'] == len(ids), 'Formula grouping changed')
    count = 3*np.bincount(group)
    sse = np.stack([np.bincount(group,(u[:,mask]**2).sum(axis=2).mean(axis=0)) for u in (x,y)])
    omitted = 1000*np.sqrt((sse.sum(axis=1,keepdims=True)-sse)/(count.sum()-count))
    change = omitted[1]-omitted[0]
    i = int(np.argmax(abs(change-b['delta_RMSE'])))
    return dict(rmse=[a['RMSE_meV_A'], b['RMSE_meV_A']], mae=[a['MAE_meV_A'], b['MAE_meV_A']],
                delta_rmse=[b[k] for k in ('delta_RMSE','lo95_RMSE','hi95_RMSE')],
                delta_mae=[b[k] for k in ('delta_MAE','lo95_MAE','hi95_MAE')],
                prediction_rms=1000*np.sqrt(np.mean((y[:,mask]-x[:,mask])**2)), per_seed=values,
                omit_range=[change.min(), change.max()], most_influential=panel.rows[ids[i]]['reduced_formula'])


def compare(data, tag, a, b, retained=False):
    return {name:contrast(data[key[0]], (*key,'retained' if retained else 'full'), tag.split('->'), (a,b))
            for name,key in MASKS.items() if not retained or name != 'low'}


def low_split(panel, seen_frames, b, p):
    """Split the existing full low mask without substituting validation-only rows."""
    key = MASKS['low']
    low = panel.masks[(*key,'full')][0]
    observed = np.isin(panel.frame, seen_frames)
    result = {}
    for kind, keep in [('seen',observed), ('unseen',~observed)]:
        use = low & keep
        counts = len(np.unique(panel.frame[use])), int(use.sum()), len(np.unique(panel.z[use]))
        panel.masks[(*key,kind)] = use, counts
        result[kind] = dict(available=len(np.unique(panel.frame[keep])), frames=counts[0], sites=counts[1],
                            contrast=contrast(panel, (*key,kind), ARMS, (b,p)))
    require(sum(v['sites'] for v in result.values()) == low.sum(), 'Incomplete low partition')
    return result


def trajectory(data, curves):
    out = {}
    for epoch, groups in curves.items():
        out[epoch] = {}
        for name, key in MASKS.items():
            samples = [np.stack([v[key[0]] for v in groups[a]]) for a in ARMS]
            _, row = paired.paired(data[key[0]], (*key,'full'), ARMS, samples)
            out[epoch][name] = [row[k] for k in ('delta_RMSE','lo95_RMSE','hi95_RMSE')]
    return out


def archived_e24(root):
    """Reuse the audited membership, not the E24 model or its training state."""
    path = ROOT/'docs/loup_f3r/e24_development.json'
    million.require_hash(path, E24_DIGEST)
    million.require_hash(root/'frozen.json', sha256(root.parent/'loup-f3r-e24/frozen.json'))
    archive = load(path)
    require(archive['engine'] == VERSION and archive['audit']['retained'] == SPLIT and
            archive['audit']['panel'] == be.XYZ, 'E24 panel drift')
    return archive


def previous_schedule(cache, data, fits, terminal, archive, ordered):
    root = cache/'loup-f3r-e24'
    out = cache/'loup-f3r-mature/development/by-formula'
    devices = set()
    result = {}
    for arm in ARMS:
        old, props, models = [], [], []
        for seed in SEEDS:
            run = f'{arm}-{seed}'
            folder, receipt, metrics = fit(root, run, 24)
            signed = archive['fits'][run]
            million.require_hash(folder/'fit.json', signed['fit'])
            # Same exposure and initialization, not the same LR schedule.
            pretrain.compare(metrics, dict(init=fits[run][2]['init'], curve=fits[run][2]['curve'][:24]))
            row, errors = read_point(out, run, 24, folder, receipt, metrics, data, devices)
            require(row == signed['points']['24'], 'E24 terminal predictions or labels changed')
            models.append(row['model'])
            props.append(row['full'])
            old.append(errors)
        result[arm] = dict(final_e24=models, force=compare(data, 'E24->E100', old, terminal[arm]),
                           ES=report.trends(ordered(arm), props))
    require(len(devices) == 1, 'Mixed E24 devices')
    return result


def score(root, out, epochs):
    cache = root.parent
    data = panels(cache)
    records, devices = {}, set()
    audit_record = load(out/'audit.json')
    runs = (*PAIRED,REPEAT) if epochs == 24 else PAIRED
    fits = {run:fit(root, run, epochs) for run in runs}
    budgets = {s:schedule(*(fits[f'{a}-{s}'][2] for a in ARMS)) for s in SEEDS}
    curves = {epoch:{a:[] for a in ARMS} for epoch in MILESTONES[epochs][:-1]}
    terminal = {a:[] for a in ('B0','P','mute','attained','repeat')}
    for run,(folder,receipt,metrics) in fits.items():
        arm, seed = run.rsplit('-',1)
        if run == REPEAT:
            pretrain.compare(metrics,fits['B0-42'][2])
        points = [24] if run == REPEAT else list(MILESTONES[epochs])
        if arm == 'P':
            budget = budgets[int(seed)]['epoch']
            if budget not in points:
                points.append(budget)
            if epochs == 24:
                points.append('mute')
        snapshots = {}
        for point in points:
            row, errors = read_point(out, run, point, folder, receipt, metrics, data, devices)
            snapshots[str(point)] = row
            if point == epochs:
                terminal['repeat' if run == REPEAT else arm].append(errors)
            elif point in curves:
                curves[point][arm].append(errors)
            if point == 'mute':
                terminal['mute'].append(errors)
            if arm == 'P' and point == budget:
                terminal['attained'].append(errors)
        records[run] = dict(fit=sha256(folder/'fit.json'), points=snapshots)
    require(len(devices) == 1, 'Mixed inference devices')
    host, device, sm = devices.pop()
    b,p = terminal['B0'],terminal['P']
    primary = compare(data,'B0->P',b,p)
    curve = trajectory(data, curves)
    curve[epochs] = {k:r['delta_rmse'] for k,r in primary.items()}
    split = low_split(data['matpes'], audit_record['matpes_seen_frames'], b, p)
    limits = PLAN['primary_delta_max_meV_A']
    def ordered(arm):
        return [records[f'{arm}-{s}']['points'][str(epochs)]['full'] for s in SEEDS]
    if epochs == 24:
        archive = report.baseline(cache)
        reference = report.historical_fits(archive, PLAN['arm'])
        old = [{h:paired.load(folder/(h+'.csv'),v)-v.ref for h,v in data.items()} for folder in archive]
        history = compare(data,'E12->B0',old,b)
        for k,target in zip(limits, PLAN['primary_rmse_meV_A']['B0'], strict=True):
            require(round(history[k]['rmse'][0],2) == target, 'Archived E12 replay failed')
        extra = dict(muted_minus_P=compare(data,'P->mute',p,terminal['mute']),
                     repeat_minus_B0=compare(data,'B0->repeat',b[:1],terminal['repeat']),
                     B0_minus_archived_E12=history, B0_minus_archived_ES=report.trends(ordered('B0'),reference))
    else:
        archive = archived_e24(root)
        require(archive['audit'] == audit_record, 'Changed TRAIN or DEV membership')
        extra = dict(e24_receipt=E24_DIGEST, E100_minus_E24=previous_schedule(cache,data,fits,terminal,archive,ordered))
    energy = report.trends(ordered('P'),ordered('B0'))
    # Same precision on both fresh arms: no rounding exemption.
    for stat in energy.values():
        stat['increases'] = int(sum(v > 0 for v in stat['delta']))
        del stat['worse_beyond_B0_rounding']
    return dict(engine=VERSION, binaries=BINARIES[sm], device=(host,device), audit=audit_record,
                curve_delta_rmse=curve, low_formula_sensitivity=split,
                epochs=MILESTONES[epochs], seeds=SEEDS, fits=records, budgets=budgets,
                units='meV/angstrom; per_seed=[delta_RMSE, delta_MAE, prediction_difference_RMS]; '
                      'delta_*=[estimate, formula_p025, formula_p975]; E meV/atom, S meV/angstrom^3',
                P_minus_B0=primary, retained_P_minus_B0=compare(data,'B0->P',b,p,True),
                within_budget_minus_B0=compare(data,'B0->attained',b,terminal['attained']),
                ES=energy, **extra,
                screen=dict(limits=limits, within_margin={k:bool(primary[k]['delta_rmse'][0] <= v)
                                                         for k,v in limits.items()},
                            low_strictly_better=bool(primary['low']['delta_rmse'][0] < 0),
                            systematic_ES_increase=[k for k,v in energy.items() if v['increases'] == 3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit','predict','score','verify'])
    parser.add_argument('root', type=Path, help='Matched pretraining run root under cache')
    parser.add_argument('out', type=Path)
    parser.add_argument('--epochs', type=int, choices=MILESTONES, default=24)
    parser.add_argument('--runs', nargs='+', choices=(*PAIRED,REPEAT))
    parser.add_argument('--budget-only', action='store_true')
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if args.stage == 'audit':
        out.mkdir()
        result = audit(root.parent) if args.epochs == 24 else archived_e24(root)['audit']
        save(out/'audit.json', result)
        print(result['overlaps'], result['populations'])
    elif args.stage == 'predict':
        require(args.runs, 'Select completed runs')
        for run in args.runs:
            predict(root, out, run, args.budget_only, args.epochs)
    else:
        result = score(root, out, args.epochs)
        path = out/f'e{args.epochs}_development.json'
        if args.stage == 'verify':
            require(json.loads(json.dumps(result,allow_nan=False)) == load(path), 'Changed development result')
        else:
            save(path, result)
        print(result['screen'], sha256(path))


if __name__ == '__main__':
    main()
