#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU paired analysis of signed terminal squared errors. No model or checkpoint selection."""
import argparse
import os
from pathlib import Path

import numpy as np

import rotate_gap as panel
import scale_gap as old
from rotate_gap import require, load, pinned, digest, save


def effects(arms,triplets):
    a,b,c,d = arms
    if arms==('RF','RT','BF','BT'):
        return {f'{b}-{a}':(-1,1,0,0), f'{d}-{c}':(0,0,-1,1), f'{c}-{a}':(-1,0,1,0),
                f'{d}-{b}':(0,-1,0,1), 'interaction':(1,-1,-1,1)}
    out = {f'{d}-{c}':(0,0,-1,1),f'{c}-{a}':(-1,0,1,0),f'{d}-{b}':(0,-1,0,1)}
    if triplets:
        out[f'{d}-{a}'] = (-1,0,0,1)
    return out


def paired(arms,sse,sites,additions=0,*,contrasts=None):
    """Resample the same whole pair/parent across all arms, origins and seeds."""
    n = len(sites)
    require(sse.shape==(len(arms),3,n,2) and sites.shape==(n,2) and n>0 and (sites>0).all(),
            'incomplete paired population')
    total = sse.sum(axis=1)
    pooled = 1000*np.sqrt(total.sum(axis=1)/(9*sites.sum(axis=0)))
    seeds = 1000*np.sqrt(sse.sum(axis=2)/(3*sites.sum(axis=0)))
    rng = np.random.default_rng(20261217)
    mass = np.full(n,1/n)
    columns = total.transpose(1,0,2).reshape(n,-1)
    draws = np.empty((10000,len(arms),2))
    for block in draws.reshape(50,200,len(arms),2):
        w = rng.multinomial(n,mass,200)
        block[:] = 1000*np.sqrt((w@columns).reshape(block.shape)/(9*(w@sites))[:,None,:])
    metrics = ['old','added'] if additions else ['DEV','TRAIN','DEV-TRAIN']
    if not additions:
        def gap(a):
            return np.concatenate((a,a[...,0:1]-a[...,1:2]),axis=-1)
        pooled,seeds,draws = map(gap,(pooled,seeds,draws))
    estimates = {}
    def add(name,v,b,s):
        estimates[name] = dict(point=v.tolist(),interval=np.quantile(b,[.025,.975],axis=0).tolist(),
                               by_seed=s.tolist())
    for i,name in enumerate(arms):
        add(name,pooled[i],draws[:,i],seeds[i])
    if contrasts is None:
        contrasts = effects(arms,additions==2)
    for key,w in contrasts.items():
        add(key,w@pooled,np.einsum('a,nam->nm',w,draws),np.einsum('a,asm->sm',w,seeds))
    return dict(groups=n,sites=sites.sum(axis=0).tolist(),metrics=metrics,estimates=estimates)


def bands(sse,sites,dose,eligible):
    # The same frame can have a different number of visits in each seed.
    require(sse.shape==dose.shape==(3,len(sites)),'incomplete dose vector')
    if not eligible:
        require(not dose.any(),'ineligible presentation')
        masks = {'ineligible':dose==0}
    else:
        masks = {'0':dose==0,'1':dose==1,'2-3':(dose>=2)&(dose<=3),'4+':dose>=4}
    out = {}
    for label,mask in masks.items():
        count = int(mask.sum(axis=0)@sites)
        out[label] = dict(frame_fits=int(mask.sum()),site_fits=count,
                          rmse=1000*np.sqrt(sse[mask].sum()/(3*count)) if count else None)
    return out


def analyze(arms,errors,visits,pairs,families):
    split = len(pairs)
    require(split==2*old.N and errors.shape==(4,3,split+len(families)) and np.isfinite(errors).all() and
            (errors>=0).all(),'wrong error array')
    sites = np.array([int(r['sites']) for r in pairs]).reshape(-1,2)
    require(np.array_equal(sites[:,0],sites[:,1]) and sites[:,0].sum()==27721,'wrong matching')
    order = np.argsort([r['reduced_formula'] for r in pairs[::2]])
    both = np.all(visits[0,:,:,0,:old.N]>0,axis=(0,1))
    idx = order[both[order]]
    matched = errors[:,:,:split].reshape(4,3,-1,2)
    result = dict(full=paired(arms,matched[:,:,order],sites[order]),common_pairs=len(idx),
                  common_sites=int(sites[idx,0].sum()))
    if len(idx)==len(order):
        result['common_same_as_full'] = True
    else:
        result['common'] = paired(arms,matched[:,:,idx],sites[idx])
    strata = {}
    extra = np.array([int(r['additions']) for r in families])
    n = np.array([int(r['sites']) for r in families])
    for d in (1,2,3):
        mask = extra==d
        grouped = errors[:,:,split:][:,:,mask].reshape(4,3,-1,d+1)
        count = n[mask].reshape(-1,d+1)
        require((count==count[:,0:1]).all(),'inconsistent parent sizes')
        def origins(a):
            return np.stack((a[...,0],a[...,1:].sum(axis=-1)),axis=-1)
        r = paired(arms,origins(grouped),origins(count),d)
        r['bands'] = {}
        for i,arm in enumerate(arms):
            mode = int(arm[1]=='T')
            hist = visits[int(arm.endswith('72')),mode,:,0,old.N:][:,mask].reshape(3,-1,d+1)
            parts = {}
            for label,sl in [('old',slice(1)),('added',slice(1,None))]:
                parts[label] = bands(grouped[i,:,:,sl].reshape(3,-1),count[:,sl].ravel(),
                                     hist[:,:,sl].reshape(3,-1),mode or label=='old')
            r['bands'][arm] = parts
        strata[f'+{d}'] = r
    return dict(matched=result,train=strata)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('e24',help='signed E24 errors receipt')
    cli.add_argument('--e72',help='signed H72 errors receipt if authorized')
    args = cli.parse_args()
    require(Path.cwd().parent==panel.HOME and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    def read(epochs,sha):
        meta = load(Path(f'errors{epochs}.json'),sha)
        data = np.load(pinned(Path(f'errors{epochs}.npy'),meta['sse']),allow_pickle=False)
        return meta,data
    base,data = read(24,args.e24)
    arms = tuple(base['arms'])
    require(arms==('RF','RT','BF','BT'),'incomplete E24 design')
    if args.e72:
        follow,late = read(72,args.e72)
        first = follow['arms'][0][0]
        require(follow['arms']==[first+'F',first+'T'] and follow['dose']==base['dose'] and
                follow['e24']==base['development'] and first==base['diagnostic'],'unmatched follow-up')
        data = np.concatenate((data[[arms.index(a) for a in follow['arms']]],late))
        arms = tuple(a+e for e in ('24','72') for a in follow['arms'])
    dose = load(Path('dose.json'),base['dose'])
    visits = np.load(pinned(Path('visits.npy'),dose['visits']),allow_pickle=False)
    result = analyze(arms,data,visits,old.probe(),panel.family_rows(dose['freeze']))
    require(result['matched']['common_pairs']==dose['common'],'changed common subset')
    out = Path('score72.json' if args.e72 else 'score24.json')
    save(out,dict(**result,e24=args.e24,e72=args.e72,dose=base['dose'],arms=arms,seeds=old.SEEDS,
                  units='meV/Angstrom',script=digest(Path(__file__))))
    for label,section in [('matched',result['matched']['full']),*result['train'].items()]:
        print(label)
        for name,value in section['estimates'].items():
            print(name,np.round(value['point'],4),np.round(value['interval'],4).tolist())


if __name__=='__main__':
    main()
