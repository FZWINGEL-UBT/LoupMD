#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only Cavity v3 screen. F4F is an arm; FACTO is the V48 reconstruction."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

import ceiling_score as ceiling
import facto_score as facto
import medium_score as history
from rotate_effects import force
from scale_base import HOME, digest, pinned, require, save

ROOT = HOME/'loup-f4-screen-v1'
FACTO = '45e8188bdba454a027edb2ebd055f2f90133c321a5779c547cb9dac57565a22d'
RUNTIME = '1b2d92d4b0cc527be085dd06b29a534f209a59bfaa47fe1ce6f02e0f30d45a7c'
SCORES = 'c3d5cabb49332bd54fc2c321af9940d0b2aa70b655f3df1146f38e4eb311be9c'
ORDERS = '79446748f68fc0da68e95bfe65872e0a5a09640ee98d28b613d336e111a63fc0'
N, EPOCH = 16384, 32
SEEDS = ceiling.SEEDS
REFERENCES = {'V44':'B', 'MIRAP-M':'M', 'FACTO':'F'}
ARMS = tuple('F4'+letter for letter in 'ABCDEFGH')
SECONDARY = ('GE','EB','BC','CD','EF','HG','BA','FC','CA')
PRIMARY = 'F4G-FACTO'
WORK = ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')


def controls():
    """The signed historical panel is independent of every F4 QA or training file."""
    prior = history.load(HOME/'loup-f3r-mature/development/facto-v1/facto_score.json',SCORES)
    require(prior['data']==ceiling.DATA and prior['training']==FACTO and prior['runtime']==RUNTIME and
            prior['medium']==facto.MEDIUM and prior['controls']==history.CONTROL,'Different reference study')
    reference,_ = facto.runtime_gate(FACTO,RUNTIME)
    anchors,orders = history.release(history.ORIGINAL,'ceiling',history.CONTROL)
    middle,_ = history.release(history.MEDIUM,'medium',facto.MEDIUM)
    for root in (history.ORIGINAL,history.MEDIUM,history.FACTO):
        pinned(root/'orders.json',ORDERS)
    sources = {'V44':(history.ORIGINAL,anchors), 'MIRAP-M':(history.MEDIUM,middle),
               'FACTO':(history.FACTO,reference)}
    return prior,sources,orders


def approved(training,orders):
    # Use the launcher's CPU-only verifier to bind its release, runtime groups,
    # commands, V49 checkpoint layout and native evaluation to the training SHA.
    import f4_screen
    require(Path(f4_screen.__file__).samefile(ROOT/'tools/loup_f3r_screen/f4_screen.py'),
            'Load the verifier from the signed F4 screen root')
    ledger = f4_screen.verify(training)
    expected = {f'{a}-C-{N}-{s}' for a in ARMS for s in SEEDS}
    require(ledger['data']==ceiling.DATA and ledger['facto']==FACTO and ledger['facto_runtime']==RUNTIME and
            set(ledger['fits'])==set(ledger['resources'])==expected,'Require the complete 24-cell F4 release')
    pinned(ROOT/'results/runtime.json',ledger['runtime'])
    require(history.load(ROOT/'orders.json',ORDERS)==orders,'Different order ledger')
    return ledger


def inventory(sources,orders,prior):
    fits,clocks = {},{}
    for label,(root,ledger) in sources.items():
        arch = REFERENCES.get(label,label)
        for seed in SEEDS:
            key = f'{N}-{seed}'
            name = f'{arch}-C-{key}'
            folder = root/'runs'/name
            row = history.load(folder/'fit.json',ledger['fits'][name])
            require((row['name'],row['arch'],row['recipe'],row['seed'],row['n'],row['prepared'])==
                    (name,arch,'C',seed,N,ledger['prepared']),'Wrong recipe, seed, data or admission')
            expected = sources['V44'][1]['anchors'][key]['anchor.loupf']
            require(row['anchor']==ledger['anchors'][key]['anchor.loupf']==expected,'Different TRAIN anchor')
            files = row['files']
            require(files['epoch-32.loupf']==files['final.loupf'],'Not the terminal checkpoint')
            text = pinned(folder/'train.log',files['train.log']).read_text()
            draws = re.findall(r'^\[Draw\] epoch=(\d+) hash=([0-9a-f]+)',text,re.M)
            require(draws==[(str(i),v) for i,v in enumerate(orders[key],1)] and len(draws)==EPOCH,
                    f'Wrong exposure sequence: {name}')
            final = row['curve'][-1]
            require(final['epoch']==EPOCH and final['updates']==ceiling.STEPS and
                    final['structures']==N*EPOCH==ceiling.BATCH*ceiling.STEPS,'Not the fixed endpoint')
            clock = dict(host=row['host'],gpu=row['gpu'],train_s=final['train_s'])
            if label in REFERENCES:
                signed = prior['clocks'][name]
                require((clock['host'],clock['gpu'],clock['train_s'])==
                        (signed['host'],signed['gpu'],signed['terminal_s']),'Reference timing changed')
            if label=='FACTO' or label in ARMS:
                usage = ledger['resources'][name]
                require(0<clock['train_s']==usage['train_s']<=usage['wall_s'] and usage['peak_kib']>0,
                        'Incorrect process or training cost')
                clock.update(wall_s=usage['wall_s'],peak_kib=usage['peak_kib'])
            if label in ARMS:
                ref = fits['FACTO',seed][1]
                require(re.search(r'^\[S1\] F4=Cavity-v3 variant='+arch[-1]+r'\b',text,re.M) and
                        row['header']['stats'] is None and row['header']['e0']==ref['header']['e0'],
                        'Inactive F4 variant or changed energy reference')
                require(all(row[k]==ref[k] for k in ('host','gpu','sm')),'Not the signed seed device')
                for a,b in zip(row['curve'],ref['curve'],strict=True):
                    require(all(a[k]==b[k] for k in WORK),f'Work or 6 Å list differs: {name}')
                clock['train_over_facto'] = clock['train_s']/clocks['FACTO'][str(seed)]['train_s']
            clocks.setdefault(label,{})[str(seed)] = clock
            fits[label,seed] = folder,row
    return fits,clocks


def contrasts(labels):
    basis = dict(zip(labels,np.eye(len(labels),dtype=int)))
    pairs = [('FACTO','MIRAP-M'),('FACTO','V44')]
    if 'F4G' in basis:
        pairs.extend((a,'FACTO') for a in ARMS)
        pairs.extend(('F4'+x,'F4'+y) for x,y in SECONDARY)
    return {f'{x}-{y}':basis[x]-basis[y] for x,y in pairs}


def check_replay(measures,signed):
    for label,arch in REFERENCES.items():
        for field in ('per_seed','pooled'):
            require(np.allclose(measures[field][label],signed[field][arch+'-C'],rtol=0,atol=1e-10),
                    (label,field,'Reference force drift'))
    for current,old in (('FACTO-MIRAP-M','F-M-C'),('FACTO-V44','F-B-C')):
        for field in ('rmse','mae','per_seed','omit_range'):
            require(np.allclose(measures['effects'][current][field],signed['effects'][old][field],
                                rtol=0,atol=1e-10),(current,field,'Reference contrast drift'))


def endpoint(panels,role,fits,labels,vectors,signed):
    panel = panels[N if role=='fit' else 'eval']
    pending,heads = {},[]
    worst = 0.
    for label in labels:
        errors,metrics = [],[]
        for seed in SEEDS:
            folder,row = fits[label,seed]
            file = f'E{EPOCH}-{role}.csv'
            csv = pinned(folder/file,row['files'][file])
            core = history.CORES[REFERENCES[label]] if label in REFERENCES else 4
            with csv.open() as stream:
                require(next(stream).strip()==f'# zbl={core}',f'Unexpected core: {csv}')
            # Exact field layout, every frame/site/Z, reference labels and finiteness.
            err = ceiling.paired_screen.load(csv,panel)-panel.ref
            errors.append({'omat24':err})
            point = row['curve'][-1]
            h = point[role]
            require(point['atoms']==len(panels[N].frame)*EPOCH and all(0<=h[k]<np.inf for k in 'EFS'),
                    'Exposure or native metric mismatch')
            delta = abs(1000*np.sqrt(np.mean(err*err))-h['F'])
            require(delta<=.01,(csv,'Native force mismatch',delta))
            worst = max(worst,delta)
            metrics.append([h['E'],h['S']])
        if label in REFERENCES:
            require(metrics==signed['heads']['per_seed'][REFERENCES[label]+'-C'],'Reference E/S drift')
        pending[label] = errors
        heads.append(metrics)
    raw = np.asarray(heads)
    pooled = np.sqrt(np.mean(raw*raw,axis=1))
    result = dict(max_native_F_difference=worst,heads=dict(pooled=dict(zip(labels,pooled.tolist())),
        per_seed=dict(zip(labels,heads)),effects={name:dict(pooled=(v@pooled).tolist(),
        per_seed=np.einsum('a,asm->sm',v,raw).tolist()) for name,v in vectors.items()}))
    for target in ((str(N),'core') if role=='fit' else ('eval',)):
        key = ('omat24',target)
        frames = 256 if target=='core' else len(panel.rows)
        mask = panel.frame<frames
        panel.masks = {key:(mask,(frames,int(mask.sum()),len(np.unique(panel.z[mask]))))}
        measures = result[target] = force(panel,key,pending,vectors)
        check_replay(measures,signed[target])
    return result


def score(training):
    prior,sources,orders = controls()
    if training is not None:
        ledger = approved(training,orders)
        sources.update(dict.fromkeys(ARMS,(ROOT,ledger)))
    panels = ceiling.population(HOME/'loup-f3r-ceiling-v1')
    require(len(panels['eval'].rows)==2048,'Not the frozen internal holdout')
    fits,clocks = inventory(sources,orders,prior)
    labels = tuple(sources)
    vectors = contrasts(labels)
    key = f'{N}-{EPOCH}'
    result = {role:endpoint(panels,role,fits,labels,vectors,prior['results'][key][role])
              for role in ('eval','fit')}
    if training is None:
        return result
    pooled = result['eval']['eval']['pooled']
    return dict(status='SCORED',training=training,prepared=ledger['prepared'],runtime=ledger['runtime'],
                data=ceiling.DATA,orders=ORDERS,facto=FACTO,facto_runtime=RUNTIME,
                controls=SCORES,seeds=SEEDS,units=prior['units'],primary=PRIMARY,
                below_245={a:bool(pooled[a][0]<245) for a in ARMS},clocks=clocks,results={key:result})


def hold(reason,training=None):
    # No estimates, partial roster, ranking or substitute for Gate 1.
    return dict(status='HOLD',reason=reason,training=training,data=ceiling.DATA,orders=ORDERS,
                controls=SCORES,primary=PRIMARY,required_arms=ARMS,required_seeds=SEEDS)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('controls')
    stop = sub.add_parser('hold',help='Record a pre-release stop without reading candidate outputs')
    stop.add_argument('reason',choices=('numerical-clearance','incomplete-roster','release-withheld'))
    stop.add_argument('out',type=Path)
    for stage in ('score','verify'):
        cmd = sub.add_parser(stage)
        cmd.add_argument('training',help='Approved results/f4.json SHA-256, all 24 fits')
        cmd.add_argument('out',type=Path)
    args = cli.parse_args()
    if args.stage=='controls':
        result = score(None)
        print('CONTROL QA ONLY; historical FACTO C holdout RMSE/MAE:',result['eval']['eval']['pooled']['FACTO'])
        return
    if args.stage=='verify':
        expected = args.out.read_bytes()
        result = score(args.training)
        require(expected==(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),
                'Changed paired screen')
    else:
        require(not args.out.exists(),'Use a new receipt')
        if args.stage=='hold':
            result = hold(args.reason)
        else:
            try:
                result = score(args.training)
            except (OSError,ValueError,KeyError) as error:
                # The signed readers signal absent files, rejected checks or
                # missing manifest fields. Preserve the refusal and fail the run.
                save(args.out,hold(f'{type(error).__name__}: {error}',args.training))
                print('HOLD',digest(args.out),flush=True)
                raise
        save(args.out,result)
    print(digest(args.out))


if __name__=='__main__':
    main()
