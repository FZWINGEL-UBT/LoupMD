#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Score signed nested TRAIN fits; no inference, external controls or DEV labels."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from ase.data import atomic_numbers

from scale_base import HOME, digest, pinned, require, save

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'loup_f_gate1'))
import paired_screen

DATA = '88a4bb1b03d12efa28d1326b0972849a87eb377adc9890ad3b1d6fcc405f9b84'
TIERS = (256,2048,16384)
SEEDS = (42,43,44)
RECIPES = ('C','P','W','R','N','O','X','A')
BATCH, STEPS = 128,4096


class Panel:
    """The signed TRAIN extxyz has one frame per formula; preserve its native atom order."""
    def __init__(self,root,label,manifest):
        def path(ext):
            name = label+'.'+ext
            return pinned(root/name,manifest['files'][name]['sha256'])
        with path('csv').open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.formulas = [r['reduced_formula'] for r in self.rows]
        self.length = np.array([int(r['sites']) for r in self.rows])
        n = len(self.rows)
        self.frame = np.repeat(np.arange(n),self.length)
        self.start = np.cumsum(self.length)-self.length
        self.z = np.empty(len(self.frame),int)
        self.ref = np.empty((len(self.frame),3))
        stats = manifest['sets'][label]
        require(n==len(set(self.formulas))==stats['frames'] and len(self.frame)==stats['sites'],label)
        i = 0
        with path('xyz').open('rb') as f:
            for k,row in enumerate(self.rows):
                require(f.tell()==int(row['byte_offset']) and int(next(f))==self.length[k] and
                        int(row['frame'])==k and row['weight']=='1','TRAIN index or frame size')
                h = next(f).decode().split()
                require('sid='+row['uid'] in h and 'Properties=species:S:1:pos:R:3:forces:R:3' in h,
                        'TRAIN identity or force schema')
                for _ in range(self.length[k]):
                    symbol,_,_,_,x,y,z = next(f).split()
                    self.z[i] = atomic_numbers[symbol.decode()]
                    self.ref[i] = x,y,z
                    i += 1
            require(not f.read(1) and np.isfinite(self.ref).all(),'Unsigned tail or invalid reference')


def population(root):
    release = json.loads(pinned(root/'manifest.json',DATA).read_text())
    require(release['protocol']=='T-ceiling-v1' and release['head']=='omat24' and
            release['frame_weight']==1 and release['epochs_are_permutations'],'Wrong TRAIN study')
    panels = {n:Panel(root,f'fit-{n}',release) for n in TIERS}
    panels['eval'] = Panel(root,'eval',release)
    big = panels[TIERS[-1]]
    for key in ('parent','uid','trajectory','raw_mic_sha256','stem','tag','reduced_formula'):
        require({r[key] for r in big.rows}.isdisjoint(r[key] for r in panels['eval'].rows),key)
    for n in TIERS[:-1]:
        p = panels[n]
        require(big.formulas[:n]==p.formulas and np.array_equal(big.ref[:len(p.frame)],p.ref) and
                np.array_equal(big.z[:len(p.frame)],p.z) and
                all(r['frame_sha256']==big.rows[i]['frame_sha256'] for i,r in enumerate(p.rows)),
                'Different nested prefix')
    return panels


def cells():
    for n in TIERS:
        for recipe in RECIPES if n==TIERS[-1] else ('C','P'):
            for arch in 'BS':
                yield n,recipe,arch


def terminal(n):
    return STEPS*BATCH//n


def force_rows(path,panel,arch):
    with path.open() as f:
        require(next(f).strip()==('# zbl=2' if arch=='B' else '# zbl=3'),f'Wrong core: {path}')
    # The Gate 1 reader checks header, shape, finite values, every Z, frame,
    # site index and reference force before returning the restored total forces.
    err = paired_screen.load(path,panel)
    err -= panel.ref
    sq = np.einsum('ij,ij->i',err,err)
    np.abs(err,out=err)
    return np.column_stack((np.add.reduceat(sq,panel.start),np.add.reduceat(err.sum(axis=1),panel.start)))


def collect(root,ledger,panels):
    force,heads,checks = {},{},{}
    names = {f'{a}-{r}-{n}-{s}' for n,r,a in cells() for s in SEEDS}
    require(set(ledger['fits'])==names and len(names)==72 and ledger['data']==DATA,'Unexpected runs or data')
    for n,r,a in cells():
        for seed in SEEDS:
            name = f'{a}-{r}-{n}-{seed}'
            folder = root/'runs'/name
            row = json.loads(pinned(folder/'fit.json',ledger['fits'][name]).read_text())
            require((row['name'],row['arch'],row['recipe'],row['n'],row['seed'],row['prepared'])==
                    (name,a,r,n,seed,ledger['prepared']),'Wrong recipe or tier')
            files = row['files']
            for fn in ('epoch-0.loupf','epoch-32.loupf','final.loupf','train.log'):
                pinned(folder/fn,files[fn])
            require(terminal(n)!=32 or files['final.loupf']==files['epoch-32.loupf'],'Aliased endpoint')
            curve = {item['epoch']:item for item in row['curve']}
            checks[name] = {}
            for epoch in sorted({32,terminal(n)}):
                metric = curve[epoch]
                require(metric['updates']*BATCH==metric['structures']==n*epoch and
                        metric['atoms']==epoch*len(panels[n].frame) and np.isfinite(metric['loss']),name)
                for role in ('eval','fit'):
                    panel = panels[n if role=='fit' else role]
                    fn = f'E{epoch}-{role}.csv'
                    stats = force_rows(pinned(folder/fn,files[fn]),panel,a)
                    valid = metric[role]
                    rmse = 1000*np.sqrt(stats[:,0].sum()/(3*len(panel.frame)))
                    delta = rmse-valid['F']
                    require(abs(delta)<=.01 and all(0<=valid[k]<np.inf for k in 'EFS'),(name,fn,delta))
                    checks[name][fn] = delta
                    key = n,r,a,seed,epoch,role
                    force[key] = stats
                    heads[key] = [valid['E'],valid['S']]
    return force,heads,checks


def estimands(groups):
    """Contrasts on metric values, never linear combinations of predictions."""
    effects = {}
    def add(plus,minus):
        effects[plus+'-'+minus] = {plus:1,minus:-1}
    for tag in groups:
        a,r,n,epoch = tag.split('-')
        if a=='S':
            add(tag,'B'+tag[1:])
        for ref in (['C','P'] if r=='X' else ['C'] if r!='C' else []):
            add(tag,f'{a}-{ref}-{n}-{epoch}')
            if a=='S':
                effects[f'gap-{r}-{ref}-{n}-{epoch}'] = {tag:1,'B'+tag[1:]:-1,
                    f'S-{ref}-{n}-{epoch}':-1,f'B-{ref}-{n}-{epoch}':1}
    # Changing full FIT support is not paired. Only core and eval have both sizes.
    for n,smaller in zip(TIERS[1:],TIERS):
        for a in 'BS':
            for r in 'CP':
                for e,f in ((32,32),(terminal(n),terminal(smaller))):
                    left,right = f'{a}-{r}-{n}-{e}',f'{a}-{r}-{smaller}-{f}'
                    if left in groups and right in groups:
                        add(left,right)
    return effects


def aggregate(panel,groups):
    """Pair all models, visits and seeds before resampling the unique formula rows."""
    order = np.argsort(panel.formulas)
    columns = [3*panel.length]
    singles = {}
    for name,runs in groups.items():
        v = np.stack(runs)
        require(v.shape==(3,len(order),2),'Wrong number of fits or formula rows')
        totals = v.sum(axis=1)/(3*len(panel.frame))
        singles[name] = 1000*np.column_stack((np.sqrt(totals[:,0]),totals[:,1]))
        columns.extend(v.mean(axis=0).T)
    table = np.column_stack(columns)[order]
    rng = np.random.default_rng(20261217)
    boot = np.empty((2001,table.shape[1]))
    boot[0] = table.sum(axis=0)
    # Equivalent to indexing and summing each replicate in rotate_effects,
    # but without materializing a replica × 16k × (all models) tensor.
    for start in range(1,len(boot),50):
        draw = rng.integers(len(table),size=(50,len(table)))
        counts = np.stack([np.bincount(d,minlength=len(table)) for d in draw])
        boot[start:start+50] = counts @ table
    estimates = boot[:,1:]/boot[:,:1]
    np.sqrt(estimates[:,::2],out=estimates[:,::2])
    estimates *= 1000
    metric = {k:estimates[:,2*i:2*i+2] for i,k in enumerate(groups)}
    effects = {}
    for label,terms in estimands(groups).items():
        per_seed = sum(w*singles[k] for k,w in terms.items())
        delta = sum(w*metric[k] for k,w in terms.items())
        lower,upper = np.percentile(delta[1:],(2.5,97.5),axis=0)
        effects[label] = dict(per_seed=per_seed.tolist(),rmse=[delta[0,0],lower[0],upper[0]],
                              mae=[delta[0,1],lower[1],upper[1]])
    return dict(formulas=len(order),sites=len(panel.frame),pooled={k:v[0].tolist() for k,v in metric.items()},
                per_seed={k:v.tolist() for k,v in singles.items()},effects=effects)


def head_scores(groups):
    values = {k:np.asarray(v) for k,v in groups.items()}
    pooled = {k:np.sqrt((v*v).mean(axis=0)) for k,v in values.items()}
    changes = {label:dict(pooled=sum(w*pooled[k] for k,w in terms.items()).tolist(),
                          per_seed=sum(w*values[k] for k,w in terms.items()).tolist())
               for label,terms in estimands(groups).items()}
    return dict(per_seed=groups,pooled={k:v.tolist() for k,v in pooled.items()},effects=changes)


def transfer(holdout,heads):
    def resolved(name,metric):
        values = holdout['effects'][name]
        _,lo,hi = values[metric]
        x = np.asarray(values['per_seed'])[:,int(metric=='mae')]
        if hi<0 and (x<0).sum()>=2:
            return -1
        if lo>0 and (x>0).sum()>=2:
            return 1
        return 0
    safety,energy,gains = {},{},{}
    metrics = ('rmse','mae')
    for a in 'BS':
        c,p = [f'{a}-{r}-16384-32' for r in 'CP']
        key = p+'-'+c
        safety[a] = holdout['pooled'][p][0]<1.25*holdout['pooled'][c][0]
        energy[a] = (heads['pooled'][p][0]<=.95*heads['pooled'][c][0] and
                     sum(x[0]<0 for x in heads['effects'][key]['per_seed'])>=2)
        gains[a] = {k:resolved(key,k)<0 for k in metrics}
    shift = {k:resolved('gap-P-C-16384-32',k) for k in metrics}
    signal = any(energy.values()) or any(any(v.values()) for v in gains.values()) or any(shift.values())
    return dict(force_safety=safety,energy_gain=energy,force_gain=gains,gap_direction=shift,
                numeric_condition=all(safety.values()) and signal,authorization=False)


def score(root,training):
    ledger = json.loads(pinned(root/'results/ceiling.json',training).read_text())
    prepared = json.loads(pinned(root/'prepared.json',ledger['prepared']).read_text())
    require(prepared['data']==ledger['data']==DATA and prepared['build']==ledger['build'] and
            set(prepared['names'])==set(ledger['fits']),'Unsigned data, build or incomplete cells')
    panels = population(root.parent/'loup-f3r-ceiling-v1')
    force,heads,checks = collect(root,ledger,panels)
    results = {}
    for target in ('eval','core',*TIERS):
        role = 'eval' if target=='eval' else 'fit'
        panel = panels[256 if target=='core' else target]
        x,y = {},{}
        for n,r,a in cells():
            if target not in ('eval','core',n):
                continue
            for e in sorted({32,terminal(n)}):
                name = f'{a}-{r}-{n}-{e}'
                keys = [(n,r,a,s,e,role) for s in SEEDS]
                x[name] = [force[k][:len(panel.rows)] for k in keys]
                if target!='core':
                    y[name] = [heads[k] for k in keys]
        record = results[str(target)] = dict(force=aggregate(panel,x))
        if y:
            record['heads'] = head_scores(y)
    diffs = [(abs(v),name,file) for name,run in checks.items() for file,v in run.items()]
    return dict(data=DATA,training=training,prepared=ledger['prepared'],seeds=SEEDS,
                units=dict(force=['RMSE meV/A','MAE meV/A'],heads=['RMSE meV/atom','RMSE meV/A^3'],
                           intervals=['estimate','formula_p025','formula_p975']),results=results,
                qa=dict(fits=len(checks),predictions=len(diffs),max_native_F_difference=max(diffs)),
                transfer=transfer(results['eval']['force'],results['eval']['heads']))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('score','verify'))
    ap.add_argument('training',help='Approved results/ceiling.json SHA256')
    ap.add_argument('out',type=Path)
    args = ap.parse_args()
    result = score(HOME/'loup-f3r-ceiling-run-v1',args.training)
    if args.stage=='score':
        require(not args.out.exists(),'Use a new receipt')
        save(args.out,result)
    else:
        require(json.loads(args.out.read_text())==json.loads(json.dumps(result,allow_nan=False)),'Changed score')
    print(digest(args.out),result['qa'],result['transfer'])


if __name__=='__main__':
    main()
