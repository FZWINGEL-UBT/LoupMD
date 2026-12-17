#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Audit all completed curve checkpoints and compare reached, not interpolated, budgets."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

import pilot_b0
import report
from curve_fit import ARMS, DRAWS, GYM, MD, SPLIT, STEPS, command, directory, inputs, require
from curve_predict import verify
from curve_split import BUCKETS, MASKS
from screen import HEADS, digests, fields, save, sha256

LIMITS = dict(general=-5., rare=-10., validation_low=0.)


def panels(root, meta):
    result = {}
    for head in HEADS:
        frames = report.labels(root / 'split' / f'valid-{head}.xyz')
        panel = report.pilot_panel(frames)
        panel.rows = []
        panel.masks = {}
        rowdata = meta['valid'][head]
        for frame, row in zip(frames, rowdata, strict=True):
            require(frame.info['matpes_id' if head == 'matpes' else 'sid'] == row['uid'], 'Wrong frame')
            panel.rows.append(dict(row, reduced_formula=row['formula']))
        for bucket in BUCKETS:
            if MASKS[bucket][0] != head:
                continue
            mask = np.zeros(len(panel.frame), dtype=bool)
            offset = 0
            for row in rowdata:
                if row['bucket'] == bucket:
                    mask[offset + np.array(row['sites'])] = True
                offset += row['atoms']
            n = len(np.unique(panel.frame[mask]))
            require(n == 96, f'Incomplete {bucket} slice')
            panel.masks[(*MASKS[bucket], 'slice')] = mask, (n, int(mask.sum()), len(np.unique(panel.z[mask])))
        result[head] = frames, panel
    return result


def metrics(err):
    return dict(rmse=float(np.sqrt(np.mean(err**2))*1000), mae=float(np.mean(np.abs(err))*1000))


def native_epochs(log, arm, count):
    if arm == 'B0':
        rows = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)', log)
        require([(r[0], int(r[-1])) for r in rows] == [('matpes', 96), ('omat24', 192)]*5,
                'Wrong legacy validation rows')
        return [{h:dict(zip('EFS', map(float, values[:3]))) for h,*values in rows[i:i+2]} for i in range(0,10,2)]
    rows = fields(log, 'Valid')
    require([(r['head'], int(r['epoch']), int(r['nE']), int(r['nF']), int(r['nS'])) for r in rows] ==
            [(h, i, n, f, 6*n) for i in range(count+1) for h,n,f in [('matpes',96,4830),('omat24',192,7869)]],
            'Wrong F3R validation rows')
    return [{r['head']:{k:float(r[k]) for k in 'EFS'} for r in rows[i:i+2]} for i in range(0,len(rows),2)]


def collect(cache, root, seed, arm, data, short=False):
    count = 1 if short else 4
    folder = directory(root, arm, seed, short)
    fit = verify(folder, arm, seed, short)
    plan = json.loads((folder/'command.json').read_text())
    cmd = command(root, cache, seed, arm, short)
    require(plan['command'] == cmd and plan['sha256'] == sha256(Path(cmd[0])) and plan['split'] == SPLIT
            and (plan['md'],plan['gym'],plan['seed'],plan['arm']) == (MD,GYM,seed,arm), 'Recipe or binary mismatch')
    info = json.loads((folder/'inference.json').read_text())
    legacy = arm == 'B0'
    schedule = (512,) if legacy else STEPS[:2*count]
    require(info['final'] == info['models'][str(schedule[-1])] == fit['final'] and
            set(info['models']) == set(info['predictions']) == set(map(str,schedule)), 'Stale predictions')
    log = (folder/'train.log').read_text()
    native = native_epochs(log, arm, count)
    work = fields(log, 'Work')
    record = dict(host=plan['host'], gpu=plan['gpu'], trainer=plan['sha256'], fit=fit,
                  inference_sha256=sha256(folder/'inference.json'), inference_wall_s=info['wall_s'],
                  initial=native[0], checkpoints=[])
    if legacy:
        times = [float(w['train_s']) for w in work]
        losses = list(map(float, re.findall(r'\[Epoch\s+\d+\] loss=(\S+)', log)))
        snapshots = {}
        record['driver'] = pilot_b0.BINARIES['loup_f_forces']
    else:
        times = [float(t['train_seconds']) for t in fields(log,'Timing')]
        losses = [float(w['loss']) for w in work]
        require(info['driver'] == sha256(root/'md/build/loup_f3r_md/sm_89/loup_f3r_md') and
                info['reader'] == sha256(root/'curve_ema') and info['export'] == sha256(folder/'export.log'),
                'Changed driver, reader or exports')
        record.update(driver=info['driver'], reader=info['reader'], validation_s=[float(r['seconds'])
                      for r in fields(log,'ValidationTime') if r['split']=='Valid'])
        snapshots = {int(r['step']):r for r in fields((folder/'export.log').read_text(), 'Saved')}
        require(tuple(snapshots) == schedule, 'Missing snapshot')
    require(len(times) == len(losses) == count, 'Incomplete training records')
    terminal = {}
    previous_s = 0
    for step in (range(128,513,128) if legacy else schedule):
        epoch = (step-1)//128
        if legacy:
            row = dict(step=step, train_s=times[epoch], loss=losses[epoch], full=native[epoch+1])
        else:
            snap = snapshots[step]
            row = dict(step=step, train_s=float(snap['seconds']), atoms=int(snap['atoms']), edges=int(snap['edges']))
            require(int(snap['frames']) == step*16 and snap['hash'] == DRAWS[seed][epoch], 'Wrong partial exposure')
            loss_sum = float(snap['loss_sum'])
            if step % 128 == 0:
                require(abs(row['train_s'] - times[epoch]) < 1e-6 and abs(loss_sum/128-losses[epoch]) < 1e-6
                        and row['atoms'] == int(work[epoch]['atoms']) and row['edges'] == int(work[epoch]['edges']),
                        'Snapshot disagrees with cumulative native log')
                row['loss'] = losses[epoch]
                loss_sum -= float(snapshots[step-64]['loss_sum'])
            row['loss_last_64'] = loss_sum/64
        require(previous_s < row['train_s'] <= fit['wall_s'], 'Noncumulative timing')
        previous_s = row['train_s']
        record['checkpoints'].append(row)
        if step not in schedule:
            continue
        out = folder / f'pred-{step}'
        row['ema'] = info['models'][str(step)]
        require(digests(out) == info['predictions'][str(step)] and
                (legacy or row['ema'] == sha256(folder / f'ema-{step}.f3r')), 'Changed saved EMA or prediction')
        row['masks'] = {}
        for h, (frames,panel) in data.items():
            err = report.paired.load(out / f'{h}.csv', panel) - panel.ref
            full = metrics(err)
            vals = dict(F=full['rmse'], F_mae=full['mae'])
            if not legacy:
                vals.update(report.properties(out / f'{h}_frames.csv', frames))
            if step % 128 == 0:
                ref = native[epoch+1][h]
                require(all(abs(vals[k]-ref[k]) <= (.005 if legacy else .001) for k in ref if k in vals),
                        f'{folder} {step}: native validation disagrees with saved EMA: {h} {ref} {vals}')
            row.setdefault('full', {}).setdefault(h, {}).update(vals)
            for key, (mask, _) in panel.masks.items():
                bucket, = [b for b in BUCKETS if MASKS[b] == key[:3]]
                row['masks'][bucket] = metrics(err[mask])
            if step == schedule[-1]:
                terminal[h] = err
    return record, terminal


def comparison(data, errors, base, candidate):
    scores = {}
    for bucket in BUCKETS:
        key = (*MASKS[bucket], 'slice')
        h = key[0]
        panel = data[h][1]
        mask = panel.masks[key][0]
        groups = [base, candidate]
        samples = [np.array([errors[s][a][h] for s in DRAWS]) for a in groups]
        _, estimate = report.paired.paired(panel, key, groups, samples)
        sse = np.array([np.bincount(panel.frame[mask], weights=(v[:,mask]**2).sum(axis=2).mean(axis=0),
                                    minlength=len(panel.rows)) for v in samples])
        count = np.bincount(panel.frame[mask], minlength=len(panel.rows)) * 3
        leave = 1000*np.sqrt((sse.sum(axis=1,keepdims=True)-sse)/(count.sum()-count))
        delta = leave[1]-leave[0]
        i = int(np.argmax(np.abs(delta-estimate['delta_RMSE'])))
        estimate['most_influential'] = dict(formula=panel.rows[i]['reduced_formula'], uid=panel.rows[i]['uid'],
                                            delta_without=delta[i], candidate_share=sse[1,i]/sse[1].sum())
        estimate['seed_deltas'] = [metrics(y[mask])['rmse']-metrics(x[mask])['rmse']
                                   for x,y in zip(*samples, strict=True)]
        scores[bucket] = estimate
    return dict(scores=scores, pooled_within=all(scores[b]['delta_RMSE'] <= LIMITS[b] for b in BUCKETS),
                both_seeds_within=all(max(scores[b]['seed_deltas']) <= LIMITS[b] for b in BUCKETS))


def scalar_control(primary, cache, root, data, fits, errors):
    # Re-audit and bind all original control measurements, never append to
    # their receipt or promote the secondary hypothesis to a primary screen.
    fixed = json.loads(primary.read_text())
    scalar, times = {}, {}
    for seed, matched in fits.items():
        require(matched == fixed['fits'][str(seed)], 'Primary receipt mismatch')
        r2, errors[seed]['R2'] = collect(cache, root, seed, 'R2', data)
        r1 = matched['R1']
        require(all(r1[k] == r2[k] for k in ('host','gpu','trainer','reader','driver')), 'Unmatched R2')
        ref = r1['checkpoints']
        new = r2['checkpoints']
        require([(x['atoms'], x['edges']) for x in ref] == [(x['atoms'], x['edges']) for x in new],
                'Wrong R2 exposure')
        times[seed] = new[-1]['train_s'] / ref[-1]['train_s']
        scalar[seed] = r2
    contrasts = {base:comparison(data,errors,base,'R2') for base in ('R1','B0')}
    scores = contrasts['R1']['scores']
    recovered = {}
    for key in ('general','rare'):
        target = fixed['R6_minus']['R1']['scores'][key]['delta_RMSE']
        recovered[key] = scores[key]['delta_RMSE']/target if target < 0 else None
    low = scores['validation_low']['delta_RMSE']
    supported = all(x is not None and x >= .5 for x in recovered.values()) and low <= 0 and max(times.values()) <= 1.3
    return dict(scope='Secondary exploratory R2 control on reduced DEVELOPMENT only', primary_sha256=sha256(primary),
                fits=scalar, R2_minus=contrasts, recovered=recovered, train_time_over_R1=times,
                pooled_low_delta=low, scalar_hypothesis=supported, qualification=False)


def short_control(primary, cache, root, data):
    fixed = json.loads(primary.read_text())
    require(fixed['split_sha256'] == SPLIT, 'Different primary slice')
    runs = {}
    for seed in DRAWS:
        pair = fixed['fits'][str(seed)]
        short, _ = collect(cache, root, seed, 'R6', data, short=True)
        for arm in ('R1', 'R6'):
            require(all(short[k] == pair[arm][k] for k in ('host','gpu','trainer','reader','driver')),
                    'Unmatched sensitivity')
        ref = pair['R1']['checkpoints'][-1]
        quarter = pair['R6']['checkpoints'][1]
        point = short['checkpoints'][-1]
        require(point['step'] == quarter['step'] == 128 and point['atoms'] == quarter['atoms']
                and point['edges'] == quarter['edges'] and fixed['draws'][str(seed)][0] == DRAWS[seed][0],
                'Wrong draw or work')
        deltas = {key:{b:point['masks'][b]['rmse'] - target['masks'][b]['rmse'] for b in BUCKETS}
                  for key,target in [('minus_R1_final', ref), ('minus_R6_quarter', quarter)]}
        runs[seed] = dict(short, budget=ref['train_s'], in_budget=point['train_s'] <= ref['train_s'], **deltas)
        print(seed,point['train_s'],ref['train_s'],point['masks'],point['full'],deltas)
    rejected = all(run['in_budget'] and min(run['minus_R1_final'].values()) > 0 for run in runs.values())
    return dict(scope='Reduced DEVELOPMENT schedule sensitivity only. One full cosine cycle, 128 updates.',
                primary_sha256=sha256(primary), fits=runs, schedule_explanation_rejected=rejected)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    secondary = cli.add_mutually_exclusive_group()
    secondary.add_argument('--r2-primary', type=Path, help='score R2 against the completed primary receipt')
    secondary.add_argument('--short-primary', type=Path, help='score one-epoch R6 against the primary receipt')
    args = cli.parse_args()
    root = args.root.resolve()
    meta = inputs(root/'split')
    data = panels(root, meta)
    if args.short_primary:
        save(args.out, short_control(args.short_primary, args.cache.resolve(), root, data))
        return
    errors, fits, budgets = {}, {}, {}
    for seed in DRAWS:
        records = fits[seed] = {}
        errors[seed] = {}
        for arm in ARMS:
            entry, err = collect(args.cache.resolve(),root,seed,arm,data)
            records[arm], errors[seed][arm] = entry, err
            last = entry['checkpoints'][-1]
            print(seed,arm,last['train_s'],last['masks'])
        require(len({(r['gpu'],r['host']) for r in records.values()}) == 1, 'Mixed GPUs in pair')
        r1, r6 = (records[a]['checkpoints'] for a in ('R1','R6'))
        require(records['R1']['trainer'] == records['R6']['trainer'] and
                [(r['atoms'],r['edges']) for r in r1] == [(r['atoms'],r['edges']) for r in r6], 'Unmatched F3R')
        budgets[seed] = []
        for fraction in (.5,1.):
            budget = fraction*min(r1[-1]['train_s'],r6[-1]['train_s'])
            reached = {a:max((row for row in rec['checkpoints'] if row['train_s'] <= budget),
                             key=lambda r:r['step'], default=None) for a,rec in records.items()}
            # Index the attained checkpoints only; never interpolate or select by score.
            selected = {a:r['step'] if r else None for a,r in reached.items()}
            budgets[seed].append(dict(seconds=budget, steps=selected))
            print(seed,budget,selected)
    for arm in ARMS:
        require(len({(r[arm]['trainer'],r[arm]['driver'],r[arm].get('reader')) for r in fits.values()}) == 1,
                'Mismatched paired seed binaries')
    if args.r2_primary:
        control = scalar_control(args.r2_primary, args.cache.resolve(), root, data, fits, errors)
        save(args.out, control)
        print(control['recovered'],control['train_time_over_R1'],control['pooled_low_delta'])
        return
    contrasts = {base:comparison(data,errors,base,'R6') for base in ('R1','B0')}
    result = dict(scope='Reduced DEVELOPMENT only. No selection, full-mask or physics qualification.',
                  prescribed_sources=dict(md=MD, gym=GYM), root=str(root), split_sha256=SPLIT,
                  inputs=meta['digests'], exclusions=meta['exclusion_rows'], train_counts=meta['train_counts'],
                  valid_counts=meta['valid_counts'], draws=DRAWS, fits=fits, reached=budgets, R6_minus=contrasts,
                  units='Cumulative train seconds; E meV/atom, F and masks meV/A, S meV/A^3. Full = all slice sites.',
                  criteria=LIMITS)
    save(args.out,result)
    for base,row in contrasts.items():
        for b,r in row['scores'].items():
            print(base,b,round(r['delta_RMSE'],3),[round(r[k],3) for k in ('lo95_RMSE','hi95_RMSE')],r['most_influential'])


if __name__ == '__main__':
    main()
