#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Paired MIRAP-M and FACTO-S extensions of the signed C/P TRAIN controls."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

import ceiling_score as c
from rotate_effects import force
from scale_base import HOME, digest, pinned, require, save

CONTROL = '28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760'
SCORES = 'ebc94599940151e4210d18cc77258f1653fe469d41ea778eaea2fb75e1b4d9bc'
ORIGINAL = HOME/'loup-f3r-ceiling-run-v1'
MEDIUM = HOME/'loup-f3r-medium-run-v1'
FACTO = HOME/'loup-f3r-facto-run-v1'
CORES = {'B':2,'S':3,'M':3,'F':4}
TIERS = (2048,16384)


def load(path,sha):
    return json.loads(pinned(path,sha).read_text())


def release(root,key,sha):
    ledger = load(root/'results'/(key+'.json'),sha)
    prep = load(root/'prepared.json',ledger['prepared'])
    require(ledger['data']==prep['data']==c.DATA and ledger['build']==prep['build'] and
            set(ledger['fits'])==set(prep['names']),'Unsigned split, build or incomplete study')
    return ledger,load(root/'orders.json',prep['orders'])


def inventory(sha,*,facto=None):
    old,orders = release(ORIGINAL,'ceiling',CONTROL)
    fits = {}
    def add(root,ledger,name):
        folder = root/'runs'/name
        row = load(folder/'fit.json',ledger['fits'][name])
        n,seed,a = row['n'],row['seed'],row['arch']
        key = f'{n}-{seed}'
        require(name==row['name']==f"{a}-{row['recipe']}-{key}" and row['prepared']==ledger['prepared'] and
                row['anchor']==old['anchors'][key]['anchor.loupf'],'Changed fit or anchor')
        files = row['files']
        for file in ('epoch-0.loupf','epoch-32.loupf','final.loupf'):
            pinned(folder/file,files[file])
        text = pinned(folder/'train.log',files['train.log']).read_text()
        sequence = re.findall(r'^\[Draw\] epoch=(\d+) hash=([0-9a-f]+)',text,re.M)
        require(sequence==[(str(i),v) for i,v in enumerate(orders[key],1)] and
                len(sequence)==c.terminal(n),f'Different order for {name}')
        if a=='M':
            require('[S1] MIRAP-M=1' in text,'Inactive V47')
        if a=='F':
            require('[S1] FACTO-S=1 reconstruction' in text and row['header']['stats'] is None and
                    row['header']['width']==4251136+1920+2*77,'Wrong F branch, width or calibration')
        fits[name] = folder,row
    for n in TIERS:
        for s in c.SEEDS:
            for recipe in 'CP':
                for a in 'BS':
                    add(ORIGINAL,old,f'{a}-{recipe}-{n}-{s}')
    for arch,root,kind,signature in (('M',MEDIUM,'medium',sha),('F',FACTO,'facto',facto)):
        if not signature:
            continue
        new,draws = release(root,kind,signature)
        names = {f'{arch}-{r}-{n}-{s}' for n in TIERS for s in c.SEEDS for r in 'CP'}
        require(set(new['fits'])==names and new['controls']==CONTROL and
                (arch!='F' or new['medium']==sha) and
                all(draws[f'{n}-{s}']==orders[f'{n}-{s}'] for n in TIERS for s in c.SEEDS),
                'Wrong extension pairs or draws')
        starts = {}
        for name in sorted(names):
            add(root,new,name)
            row = fits[name][1]
            key = row['n'],row['seed']
            require(starts.setdefault(key,row['files']['epoch-0.loupf'])==row['files']['epoch-0.loupf'],
                    'Initial state changed with recipe')
            ref = fits['S'+name[1:]][1]
            require(row['header']['e0']==ref['header']['e0'],'Changed E0')
            for r,t in zip(row['curve'],ref['curve'],strict=True):
                require(all(r[k]==t[k] for k in ('epoch','updates','structures','atoms',
                        's1_edges','s2_edges','tail_edges')),'Coverage or geometry differs from S')
    return fits


def effects(cells):
    col = dict(zip(cells,np.eye(len(cells),dtype=int)))
    vectors = {a+'-P-C':col[a+'-P']-col[a+'-C'] for a in CORES if a+'-C' in col}
    for a,b in (('S','B'),('M','S'),('M','B'),('F','M'),('F','B'),('F','S')):
        if a+'-C' not in col:
            continue
        for r in 'CP':
            vectors[f'{a}-{b}-{r}'] = col[a+'-'+r]-col[b+'-'+r]
        vectors[f'{a}-{b}-change'] = vectors[a+'-P-C']-vectors[b+'-P-C']
    return vectors


def endpoint(fits,panels,old,n,e,role,architectures):
    cells = tuple(a+'-'+r for a in architectures for r in 'CP')
    vectors = effects(cells)
    panel = panels[n if role=='fit' else 'eval']
    pending,heads = {},[]
    worst = 0.
    for cell in cells:
        group,metrics = [],[]
        for s in c.SEEDS:
            folder,row = fits[f'{cell}-{n}-{s}']
            path = f'E{e}-{role}.csv'
            csv = pinned(folder/path,row['files'][path])
            with csv.open() as f:
                require(next(f).strip()==f'# zbl={CORES[cell[0]]}',path)
            err = c.paired_screen.load(csv,panel)-panel.ref
            group.append({'omat24':err})
            point, = [r for r in row['curve'] if r['epoch']==e]
            h = point[role]
            require(point['updates']*c.BATCH==point['structures']==n*e and
                    point['atoms']==len(panels[n].frame)*e and all(0<=h[k]<np.inf for k in 'EFS'),
                    'Bad exposure or EMA')
            diff = abs(1000*np.sqrt(np.mean(err*err))-h['F'])
            require(diff<=.01,(folder,path,diff))
            worst = max(worst,diff)
            metrics.append([h['E'],h['S']])
        pending[cell] = group
        heads.append(metrics)
    raw = np.asarray(heads)
    pooled = np.sqrt(np.mean(raw*raw,axis=1))
    result = dict(max_native_F_difference=worst,heads=dict(pooled=dict(zip(cells,pooled.tolist())),
        per_seed=dict(zip(cells,heads)),effects={name:dict(pooled=(v@pooled).tolist(),
        per_seed=np.einsum('a,asm->sm',v,raw).tolist()) for name,v in vectors.items()}))
    for target in ([str(n),'core'] if role=='fit' else ['eval']):
        key = ('omat24',target)
        frames = 256 if target=='core' else len(panel.rows)
        mask = panel.frame<frames
        panel.masks = {key:(mask,(frames,int(mask.sum()),len(np.unique(panel.z[mask]))))}
        measures = result[target] = force(panel,key,pending,vectors)
        # The original scorer reduces frame sufficient statistics first; here
        # the historical paired evaluator recomputes them from all components.
        baseline = old['results'][target]
        for cell in ('B-C','B-P','S-C','S-P'):
            original = f'{cell}-{n}-{e}'
            require(np.allclose(measures['per_seed'][cell],baseline['force']['per_seed'][original],
                                rtol=0,atol=1e-10),'Archived seed effects changed')
            if target!='core':
                require(result['heads']['per_seed'][cell]==baseline['heads']['per_seed'][original],
                        'Archived native E/S changed')
        for recipe in 'CP':
            original = f'S-{recipe}-{n}-{e}-B-{recipe}-{n}-{e}'
            for metric in ('rmse','mae'):
                require(np.allclose(measures['effects']['S-B-'+recipe][metric],
                        baseline['force']['effects'][original][metric],rtol=0,atol=1e-10),
                        'Historical bootstrap mismatch')
    return result


def score(training,*,facto=None):
    old = load(HOME/'loup-f3r-mature/development/nested-v1/ceiling_score.json',SCORES)
    require(old['training']==CONTROL and old['data']==c.DATA,'Different historical study')
    fits = inventory(training,facto=facto)
    architectures = 'BSMF' if facto else 'BSM' if training else 'BS'
    panels = c.population(HOME/'loup-f3r-ceiling-v1')
    results = {}
    for n in TIERS:
        for e in sorted({32,c.terminal(n)}):
            results[f'{n}-{e}'] = {role:endpoint(fits,panels,old,n,e,role,architectures)
                                    for role in ('eval','fit')}
    if facto:
        clocks = {}
        for name,(_,item) in fits.items():
            curves = item['curve']
            clocks[name] = dict(gpu=item['gpu'],host=item['host'],
                                visit32_s=next(r['train_s'] for r in curves if r['epoch']==32),
                                terminal_s=curves[-1]['train_s'])
        return dict(data=c.DATA,training=facto,medium=training,controls=CONTROL,scores=SCORES,seeds=c.SEEDS,
                    units=old['units'],results=results,clocks=clocks)
    return dict(data=c.DATA,training=training,controls=CONTROL,scores=SCORES,seeds=c.SEEDS,units=old['units'],
                results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('controls')
    for stage in ('score','verify'):
        p = sub.add_parser(stage)
        p.add_argument('training',help='Approved results/medium.json SHA256')
        p.add_argument('out',type=Path)
    args = cli.parse_args()
    result = score(getattr(args,'training',None))
    if args.stage=='controls':
        print('Reproduced prior C/P force intervals and native E/S:',list(result['results']))
        return
    if args.stage=='score':
        require(not args.out.exists(),'Use a new receipt')
        save(args.out,result)
    else:
        require(json.loads(args.out.read_text())==json.loads(json.dumps(result,allow_nan=False)),'Changed M score')
    print(digest(args.out))


if __name__=='__main__':
    main()
