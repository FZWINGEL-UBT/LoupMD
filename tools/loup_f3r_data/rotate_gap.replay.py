#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Join private diagnostic ordinals to signed native presentation streams, never to the trainer."""
import argparse
from collections import Counter
import os
from pathlib import Path

import numpy as np

import scale_gap as old
import rotate_gap as panel
from rotate_gap import HOME, MP, END, ORDINARY, load, pinned, digest, records, require, save

PROOF = HOME/'loup-f3r-rotate-proof'
FREEZE = '24c9a570cede7d1d794390033cac67b63101c4447fc9ce2b7768261b303ea1c8'
HIST = '7f5041bbcdbd9d92373db77565518d55944010ae1ecb24efa376c6adfecc7fef'
TOTAL = 5000000
DRAWS = 1048576


def history():
    pairs = old.probe()
    prep = load(old.RUN/'prepared.json',old.PREP)
    require(prep['release']==panel.M5,'different M5 release')
    low,indices = old.joined(pairs,prep)
    fixed = load(HOME/'loup-f3r-scale-gap-v1/visits.json',HIST)
    require(fixed['pairs']==old.PAIRS and fixed['pool']==old.POOL and fixed['prepared']==old.PREP and
            indices==[int(r['index']) for r in pairs[1::2]],'historical pair order')
    prior = {}
    for arm in ('G','M5'):
        v = np.array([fixed['fits'][f'{arm}-{s}']['visits'] for s in old.SEEDS])
        prior[arm] = dict(total=v.sum(axis=1).tolist(),unseen=(v==0).sum(axis=1).tolist())
    return pairs[1::2],prior,low


def lookup(ids,matched,families):
    ordinals = MP+np.asarray([int(r['index']) for r in matched]+[int(r['frame']) for r in families])
    parents = np.asarray([int(r['parent'][3:]) for r in matched+families])
    require(len(np.unique(ordinals))==len(ordinals) and np.array_equal(ids[ordinals],parents),
            'wrong identity at TRAIN ordinal')
    groups,group = np.unique(parents,return_inverse=True)
    require(len(groups)==old.N+1536,'unexpected parent overlap')
    # Compact index of all occurrences, including any protected siblings. MatPES has no AGM ID.
    dense = np.full(int(ids[MP:].max())+1,-1,dtype=np.int32)
    dense[groups] = np.arange(len(groups))
    by_parent = np.full(TOTAL,-1,dtype=np.int32)
    by_parent[MP:] = dense[ids[MP:]]
    by_frame = np.full(TOTAL,-1,dtype=np.int32)
    by_frame[ordinals] = np.arange(len(ordinals))
    hist = {}
    for name,lo,hi in [('ordinary_G',MP,MP+ORDINARY),('added',MP+ORDINARY,MP+END),('protected',MP+END,TOTAL)]:
        block = by_parent[lo:hi]
        count = np.bincount(block[block>=0],minlength=len(groups))[group]
        hist[name] = dict(Counter(map(int,count[:old.N])))
        expected = [int(r['additions']) if name=='added' else int(name=='ordinary_G') for r in families]
        require(np.array_equal(count[old.N:],expected),'changed rotation families')
        if name=='added':
            require(not count[:old.N].any(),'diagnostic parent admitted for augmentation')
    return by_frame,by_parent,group,hist


def observe(path,sha,by_frame,by_parent,group):
    # Rows are exact visits, exact first update, all-parent visits, all-parent first update.
    # The producer binds these bytes to native draw/UID/parent/slot hashes in rotate_draw.csv.
    stream = np.memmap(pinned(path,sha),dtype='<u4',mode='r').reshape(72,DRAWS)
    n = len(group)
    sentinel = 72*(DRAWS//256)+1
    dose = np.zeros((4,n),dtype=np.int32)
    dose[1::2] = sentinel
    result = []
    for ep,order in enumerate(stream):
        hits = np.flatnonzero(by_parent[order]>=0)
        ordinals = order[hits]
        updates = (ep*DRAWS+hits)//256+1
        p = by_parent[ordinals]
        np.add.at(dose[2],p,1)
        np.minimum.at(dose[3],p,updates)
        i = by_frame[ordinals]
        keep = i>=0
        np.add.at(dose[0],i[keep],1)
        np.minimum.at(dose[1],i[keep],updates[keep])
        if ep+1 in (24,72):
            snapshot = dose.copy()
            snapshot[2:] = dose[2:,group]
            snapshot[snapshot==sentinel] = 0
            require(np.array_equal(snapshot[::2]>0,snapshot[1::2]>0) and
                    np.all(snapshot[0]<=snapshot[2]),'invalid first visit')
            result.append(snapshot)
    return result


def summarize(data,eligible,per_parent=1):
    count,first,parent,parent_first = data.transpose(1,0,2)
    require(eligible or not count.any(),'base selected withheld configuration')
    # Added siblings share the same parent stream; count that stream only once.
    parent = parent[:,::per_parent]
    parent_first = parent_first[:,::per_parent]
    return dict(eligible=eligible,frames=count.shape[1],total=count.sum(axis=1).tolist(),
                unseen=(count==0).sum(axis=1).tolist() if eligible else None,
                first_update_median=float(np.median(first[first>0])) if count.any() else None,
                parent_visits=parent.sum(axis=1).tolist(),parent_first_update_median=float(np.median(parent_first)),
                visits_histogram=np.bincount(count.ravel()).tolist() if eligible else None)


def audit(proof_sha):
    proof = load(PROOF/'proof.json',proof_sha)
    require(proof['primary']==old.PREP and proof['release']==panel.M5 and proof['control']==old.CONTROL and
            proof['period']==24 and proof['epochs']==72 and proof['eligible']=={'F':ORDINARY,'T':4137311},
            'different rotation contract')
    rows = records(pinned(PROOF/'rotate_draw.csv',proof['draw']))
    draws = {(r['mode'],int(r['seed']),int(r['epoch'])):r for r in rows}
    require(len(draws)==len(rows)==432,'missing order table')
    inputs = np.fromfile(pinned(PROOF/'rotate_input.bin',proof['input']),dtype='<u4')
    matched,prior,low = history()
    require(np.all(inputs[:MP]==0xffffffff) and np.array_equal(inputs[TOTAL:],low[::-1]),'wrong MatPES order')
    families = panel.family_rows(FREEZE)
    by_frame,by_parent,group,hist = lookup(inputs[:TOTAL],matched,families)
    print('Matched support',hist,flush=True)
    snapshots = np.empty((2,2,3,4,old.N+len(families)),dtype='<i4')
    for j,s in enumerate(old.SEEDS):
        for m,mode in enumerate('FT'):
            for e in range(1,73):
                ref = draws['F',s,(e-1)%24+1]
                require(all(draws[mode,s,e][k]==ref[k] for k in ('parent_fnv','slot_fnv','low_fnv')),
                        'different parent or low slots')
            key = f'{mode}-{s}.bin'
            snapshots[:,m,j] = observe(PROOF/key,proof['orders'][key],by_frame,by_parent,group)
    require(np.array_equal(snapshots[:,0,:,2:],snapshots[:,1,:,2:]) and
            np.array_equal(snapshots[:,0,:,:,:old.N],snapshots[:,1,:,:,:old.N]),'changed matched slot dose')
    require(np.array_equal(snapshots[1,:,:,2],3*snapshots[0,:,:,2]),'incorrect repeated parent doses')
    added = np.array([r['origin']=='added' for r in families])
    multiplicity = np.array([int(r['additions'])+1 for r in families])
    old_pos = np.flatnonzero(~added)
    old_per_config = np.repeat(old_pos,multiplicity[old_pos])
    require(np.array_equal(group[old.N:][old_per_config],group[old.N:]),'wrong origin pairing')
    selected = snapshots[:,:,:,:,old.N:]
    triplets = multiplicity==3
    require(np.array_equal(selected[1,1,:,0][:,triplets],selected[0,0,:,0][:,old_per_config[triplets]]),
            'T72 does not reproduce exact F24 triplet visits')
    table = {}
    for h,epochs in enumerate((24,72)):
        for m,mode in enumerate('FT'):
            values = selected[h,m]
            if mode=='T':
                k = multiplicity
                q = values[:,2]//k
                require(np.all((values[:,0]>=q)&(values[:,0]<=(values[:,2]+k-1)//k)),'unbalanced rotation')
            name = f'{mode}{epochs}'
            table[name] = dict(matched=summarize(snapshots[h,m,:,:,:old.N],True))
            for d in (1,2,3):
                for g,label in enumerate(('old','added')):
                    mask = (added==g)&(multiplicity==d+1)
                    table[name][f'+{d}_{label}'] = summarize(values[:,:,mask],mode=='T' or not g,d if g else 1)
    common = np.all(snapshots[0,:,:,0,:old.N]>0,axis=(0,1))
    path = Path('visits.npy')
    with path.open('xb') as f:
        np.save(f,snapshots,allow_pickle=False)
    print('Common matched',int(common.sum()),flush=True)
    save(Path('dose.json'),dict(proof=proof_sha,draw=proof['draw'],freeze=FREEZE,history=HIST,pairs=old.PAIRS,
         pool=old.POOL,script=digest(Path(__file__)),support=hist,historical_flat=prior,terminal=table,
         common=int(common.sum()),visits=digest(path)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('proof')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()) and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='','private CPU-only workspace')
    audit(args.proof)
