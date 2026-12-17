#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen TRAIN-only F3R variants: near-parent guard G, local L and sham S.

Kaplan et al., MatPES PBE v2025.3 (arXiv:2503.04070); Barroso-Luque et al.,
OMat24 TRAIN 241018/251210 (arXiv:2410.12771). CPU only. See CURATION.md.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from itertools import islice
from pathlib import Path

import ase
import numpy as np
from ase.data import chemical_symbols, covalent_radii

from integrity import (CHUNK, HEADS, N, ROOT, TRAIN, check_files, digest, in_workspace,
                       load_csv, million, require, training_blocks)

CACHE = Path('/mnt/homes/zwingel')
AUDIT = CACHE/'loup-f3r-integrity'
GUARD = '35f97a556a7de8b7eafafb4e1f3eaa30bbca42585cc6340bed6a4ab539cfd7dc'
SHAPE = (2,4,90,5,90,2)
CLASSES = int(np.prod(SHAPE))
SEED = 42
SCALE = 1<<20
BANDS = [.5,2,5,10,35]
ARMS = ('G','S','L')
WEIGHT = re.compile(rb' weight=([^ \n]+)')


class Census:
    def __init__(self, work):
        so = work/'curate.so'
        self.flags = ['-std=c++17','-O3','-Wall','-Wextra','-fopenmp','-fPIC','-shared']
        subprocess.run(['g++',*self.flags,Path(__file__).with_suffix('.cpp'),'-o',so],check=True,
                       env=dict(os.environ,TMPDIR=str(work)))
        self.lib = ct.CDLL(str(so))
        ptr = ct.c_void_p
        self.lib.census.argtypes = [ct.c_int,ct.c_int]+[ptr]*7
        self.lib.support_counts.argtypes = [ct.c_int,ptr,ptr,ptr,ptr,ct.c_int,ptr]
        self.lib.site_mass.argtypes = [ct.c_int,ptr,ptr,ptr,ptr]
        self.lib.support_counts.restype = self.lib.site_mass.restype = None
        self.symbols = (ct.c_char_p*90)(*(s.encode() for s in chemical_symbols[:90]))
        self.radii = np.ascontiguousarray(covalent_radii,dtype=np.float64)

    def scan(self,h,raw,forms,offsets,w,keys):
        array = ct.c_char_p*len(raw)
        off = offsets-offsets[0]
        require(off[-1]==len(keys),'site bounds')
        bad = self.lib.census(len(raw),h,array(*raw),array(*forms),self.symbols,self.radii.ctypes.data,
                              off.ctypes.data,w.ctypes.data,keys.ctypes.data)
        require(bad==len(raw),('frame parse',bad))

    def count(self,offsets,keys,parents):
        order = np.argsort(parents,kind='stable').astype(np.int32)
        count = np.zeros(CLASSES,np.int32)
        self.lib.support_counts(len(order),offsets.ctypes.data,keys.ctypes.data,parents.ctypes.data,
                                order.ctypes.data,CLASSES,count.ctypes.data)
        return count

    def mass(self,offsets,keys,w):
        result = np.zeros(CLASSES)
        self.lib.site_mass(len(w),offsets.ctypes.data,keys.ctypes.data,w.ctypes.data,result.ctypes.data)
        return result


def audit_inputs():
    g = AUDIT/'guard-v1'
    million.require_hash(g/'integrity.guard.json',GUARD)
    guard = json.loads((g/'integrity.guard.json').read_text())
    million.require_hash(AUDIT/'v1/integrity.json',guard['integrity'])
    prior = json.loads((AUDIT/'v1/integrity.json').read_text())
    check_files(ROOT,prior['code'])
    million.require_hash(g/'guard.csv',guard['guard']['guard_sha256'])
    drops = {(r['block'],int(r['frame'])):bool(int(r['near_parent_mask'])) for r in load_csv(g/'guard.csv')
             if int(r['parent_mask'])}
    require(len(drops)==10382 and sum(drops.values())==6,'wrong guard')
    return prior,guard,drops


def read_train(release,native,prior,drops):
    n = N-6
    atoms = prior['labels']['blocks']['all_TRAIN']['atoms']-134
    keys = np.empty(atoms,np.int32)
    offsets = np.zeros(n+1,np.int32)
    parents = np.empty(n,np.int32)
    numeric = np.empty((n,7))
    codes = np.empty((n,3),np.int32)
    sizes = np.empty(n,np.int32)
    strict = np.empty(n,bool)
    ids,source,omitted,traj = {},{},set(),set()
    uids,removed = [],[]
    sha = hashlib.sha256()
    inputs,head_sha = {},{}
    cursor = 0
    with (AUDIT/'v1/frames.csv').open('rb',buffering=1<<20) as f:
        def lines():
            for raw in f:
                sha.update(raw)
                yield raw.decode()
        rows = csv.reader(lines())
        fields = next(rows)
        cols = [fields.index(k) for k in ('sites','low_sites','peak_eVA','weight','max_abs_stress_eVA3','drift_eVA','min_ratio')]
        plans = training_blocks()
        for h,head in enumerate(HEADS):
            body = hashlib.sha256()
            with (release/'G'/(head+'.xyz')).open('xb',buffering=1<<20) as target:
                for b,name in enumerate(TRAIN):
                    if h!=int(b!=0):
                        continue
                    pin = plans[b]['xyz']
                    require(prior['frozen']['inputs'][pin['path']]==pin['sha256'],name)
                    input_hash = hashlib.sha256()
                    with (CACHE/pin['path']).open('rb',buffering=1<<20) as src:
                        frame = 0
                        for start in range(0,plans[b]['frames'],CHUNK):
                            raw,forms = [],[]
                            begin = cursor
                            for r in islice(rows,min(CHUNK,plans[b]['frames']-start)):
                                require(r[0]==name and int(r[1])==frame and r[2]==head and src.tell()==int(r[18]),name)
                                xyz = src.read(int(r[19]))
                                require(hashlib.sha256(xyz).hexdigest()==r[17],(name,frame))
                                input_hash.update(xyz)
                                veto = drops.pop((name,frame),None)
                                frame+=1
                                if veto:
                                    removed.append(dict(block=name,frame=frame-1,uid=r[7],parent=r[8],formula=r[9],sha256=r[17]))
                                    omitted.add(r[8])
                                    if r[14]:
                                        traj.add(r[14])
                                    continue
                                require(not traj or r[14] not in traj,'excluded trajectory reappeared')
                                raw.append(xyz)
                                forms.append(r[9].encode())
                                target.write(xyz)
                                body.update(xyz)
                                numeric[cursor]=[r[k] for k in cols]
                                offsets[cursor+1]=offsets[cursor]+int(numeric[cursor,0])
                                parents[cursor]=ids.setdefault(r[8],len(ids))
                                codes[cursor]=(b,frame-1,source.setdefault(r[12],len(source)))
                                sizes[cursor]=len(xyz)
                                strict[cursor]=veto is not None
                                uids.append((r[7]+','+r[8]).encode())
                                cursor+=1
                            native.scan(h,raw,forms,offsets[begin:cursor+1],np.ascontiguousarray(numeric[begin:cursor,3]),
                                        keys[offsets[begin]:offsets[cursor]])
                        require(frame==plans[b]['frames'] and not src.read(1) and input_hash.hexdigest()==pin['sha256'],name)
                    inputs[name]=pin
                    print('Census',name,cursor,flush=True)
            head_sha[head]=body.hexdigest()
        require(next(rows,None) is None and sha.hexdigest()==prior['sha256']['frames.csv'],'TRAIN frame index')
    require(cursor==n and offsets[-1]==atoms and not drops and strict.sum()==10376 and len(omitted)==6
            and omitted.isdisjoint(ids) and not traj and len(ids)==1782743,'guard closure')
    require(np.isfinite(numeric).all() and keys.min()>=0 and keys.max()<CLASSES,'census ranges')
    return dict(numeric=numeric,codes=codes,sizes=sizes,strict=strict,uids=uids,offsets=offsets,keys=keys,
                support=native.count(offsets,keys,parents),inputs=inputs,removed=removed,source=source,head_sha=head_sha)


def shuffle_key(n):
    # SplitMix64 finalizer (Steele, Lea & Flood, OOPSLA 2014). Only the
    # control permutation, never the environment score, depends on order.
    x = (np.arange(n,dtype=np.uint64)+SEED)*np.uint64(0x9e3779b97f4a7c15)
    x = (x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x = (x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)


def balance(score,stratum):
    # Find the clipped common multiplier in each group, then apportion the
    # last binary ticks by largest remainder. Exactly representable in FP32.
    order = np.argsort(stratum,kind='stable')
    group = stratum[order]
    starts = np.r_[0,np.flatnonzero(np.diff(group))+1]
    size = np.diff(np.r_[starts,len(order)])
    v = score[order]
    scale = size/np.add.reduceat(v,starts)
    lower = np.zeros_like(scale)
    upper = 2/np.minimum.reduceat(v,starts)
    for _ in range(60):
        y = v*scale[group]
        free = (y>.5)&(y<2)
        residual = size-np.add.reduceat(np.clip(y,.5,2),starts)
        if abs(residual).max()<1e-10:
            break
        slope = np.add.reduceat(v*free,starts)
        lower = np.where(residual>0,scale,lower)
        upper = np.where(residual<0,scale,upper)
        step = scale+np.divide(residual,slope,out=np.zeros_like(scale),where=slope>0)
        step = np.where((step>lower)&(step<upper),step,(lower+upper)/2)
        scale = np.where(abs(residual)<1e-10,scale,step)
    else:
        raise ValueError('stratum normalization failed')
    scaled = np.clip(y,.5,2)*SCALE
    ticks = scaled.astype(np.int64)
    missing = SCALE*size-np.add.reduceat(ticks,starts)
    rank = np.lexsort((np.where(ticks<2*SCALE,ticks-scaled,1),group))
    ticks[rank[np.arange(len(v))-starts[group]<missing[group]]]+=1
    require((np.add.reduceat(ticks,starts)==size*SCALE).all() and SCALE//2<=ticks.min()<=ticks.max()<=2*SCALE,
            'dyadic mass')
    local = np.empty(len(v))
    local[order]=ticks/SCALE
    control = np.empty_like(local)
    shuffled = np.lexsort((shuffle_key(len(v)),stratum))
    control[shuffled]=local[order]
    require(np.array_equal(stratum[shuffled],group) and np.array_equal(control[shuffled],local[order]),'sham permutation')
    return local,control,len(size),int((size==1).sum())


def factors(data):
    n,low,peak,w,stress,drift,_ = data['numeric'].T
    b,_,src = data['codes'].T
    count = data['support']
    value = np.power(count+32.,-.25)
    score = np.add.reduceat(value[data['keys']],data['offsets'][:-1])/n
    hold = (w!=1)|(stress>1)|(drift>.01)|(peak>35)
    quiet = 2*low>=n
    strata = (((b*len(data['source'])+src)*513+n.astype(np.int32))*2+quiet)*6+np.searchsorted(BANDS,peak,side='right')
    _,group = np.unique(strata[~hold],return_inverse=True)
    local,sham,groups,singletons = balance(score[~hold],group)
    arms = {k:w.copy() for k in ARMS}
    arms['L'][~hold]=local
    arms['S'][~hold]=sham
    eligible = quiet&(b==0)
    require(eligible.sum()==132598 and (w!=1).sum()==27381,'base weights/low')
    for weights in arms.values():
        require(np.array_equal(weights[hold],w[hold]) and np.array_equal(weights[~hold].astype(np.float32),weights[~hold]),
                'held or FP32 weight')
    return arms,eligible,dict(held=int(hold.sum()),strata=groups,singletons=singletons,
                               multiplier=distribution(local),score=distribution(score))


def distribution(x):
    return np.quantile(x,[0,.01,.1,.5,.9,.99,1]).tolist()


def info(path,release,out,frames):
    return dict(path=str(out/path.relative_to(release)),sha256=digest(path),bytes=path.stat().st_size,frames=frames)


def weighted(raw,w):
    # Do not reserialize any metadata, unit-weight frames or existing tails.
    stop = raw.index(b'\n',raw.index(b'\n')+1)
    header = raw[:stop]
    match = WEIGHT.search(header)
    tag = b' weight='+repr(float(w)).encode()
    if match:
        require(float(match[1])==1 and not WEIGHT.search(header,match.end()),'ambiguous weight')
        result = raw[:match.start()]+tag+raw[match.end():]
    else:
        result = header+tag+raw[stop:]
    new = WEIGHT.search(result,0,stop+len(tag))
    require(float(new[1])==w and result[:new.start()]+result[new.end():]==
            (raw[:match.start()]+raw[match.end():] if match else raw),'label bytes')
    return result


def emit(release,out,data,arms,eligible):
    variants = {k:{} for k in ARMS}
    trace = {}
    index = release/'index.csv'
    start = 0
    with index.open('xb',buffering=1<<20) as outidx:
        outidx.write(b'head,index,block,frame,uid,parent,sites,low_eligible,strict_drop,G,S,L\n')
        for h,head in enumerate(HEADS):
            filename = head+'.xyz'
            files = [release/k/filename for k in ARMS]
            end = 315276 if not h else N-6
            hashes = [hashlib.sha256() for _ in ARMS]
            uid = hashlib.sha256()
            with files[0].open('rb',buffering=1<<20) as g, files[1].open('xb',buffering=1<<20) as s, files[2].open('xb',buffering=1<<20) as l:
                for i in range(start,end):
                    raw = g.read(data['sizes'][i])
                    hashes[0].update(raw)
                    names = data['uids'][i]
                    require(names.count(b',')==1 and b'"' not in names and b'\n' not in names,'identity CSV')
                    uid.update(names+b'\n')
                    b,j,_ = data['codes'][i]
                    wg,ws,wl = (float(arms[k][i]) for k in ARMS)
                    outidx.write(f'{head},{i-start},{TRAIN[b]},{j},'.encode()+names+
                                 f',{int(data["numeric"][i,0])},{int(eligible[i])},{int(data["strict"][i])},{wg},{ws},{wl}\n'.encode())
                    for target,w,sha in ((s,ws,hashes[1]),(l,wl,hashes[2])):
                        row = raw if w==wg else weighted(raw,w)
                        target.write(row)
                        sha.update(row)
                require(not g.read(1) and hashes[0].hexdigest()==data['head_sha'][head],'guard bytes')
            trace[head] = dict(uid_parent=uid.hexdigest(),original_bytes=hashes[0].hexdigest())
            for k,path,sha in zip(ARMS,files,hashes,strict=True):
                record = info(path,release,out,end-start)
                require(record['sha256']==sha.hexdigest(),'XYZ write')
                record['weight_f32le_sha256']=hashlib.sha256(arms[k][start:end].astype('<f4')).hexdigest()
                variants[k][head]=record
            print('Emitted',head,end-start,flush=True)
            start=end
    return variants,trace,info(index,release,out,start)


def describe(native,data,arms,eligible):
    sites,_,peak,w,stress,drift,ratio = data['numeric'].T
    block,_,_ = data['codes'].T
    masks = {name:block==i for i,name in enumerate(TRAIN)}
    masks.update(all=slice(None),omat24=block>0,eligible=eligible,downweighted=w<1,stress=stress>1,
                 drift=drift>.01,high=peak>=5,extreme=peak>35,compressed=ratio<=.8)
    totals = {}
    for key,sel in masks.items():
        n = sites[sel]
        stats = {}
        for k,weights in arms.items():
            v = weights[sel]
            mass = v.sum()
            stats[k] = dict(frames=len(v),changed=int((v!=w[sel]).sum()),mass=float(mass),
                            atom_mass=float((v*n).sum()),ess=float(mass**2/(v*v).sum()))
        if key not in ('compressed','high'):
            for k in ('S','L'):
                for m in ('mass','atom_mass'):
                    require(abs(stats['G'][m]-stats[k][m])<1e-7,(key,m))
        totals[key]=stats
    count = data['support']
    nonzero = np.flatnonzero(count)
    head,band,z,cn,partner,compressed = np.unravel_index(nonzero,SHAPE)
    parents = count[nonzero]
    classes = {}
    for k,weights in arms.items():
        mass = native.mass(data['offsets'],data['keys'],weights)[nonzero]
        require(abs(mass.sum()-totals['all'][k]['atom_mass'])<1e-6,'weighted class support')
        classes[k]={}
        for h,name in enumerate(HEADS):
            idx = head==h
            def group(mask):
                subset = mask&idx
                return dict(classes=int(subset.sum()),mass=float(mass[subset].sum()))
            by_z = np.bincount(z[idx],weights=mass[idx],minlength=90)
            classes[k][name]=dict(total=group(idx),low=group(band<2),quiet=group(band==0),low_CN=group(cn==0),
                low_low_CN=group((band<2)&(cn==0)),quiet_low_CN=group((band==0)&(cn==0)),
                high=group(band==3),high_compressed=group((band==3)&(compressed==1)),
                singleton=group(parents==1),few=group(parents<=10),common=group(parents>=100),
                elements={chemical_symbols[i]:float(by_z[i]) for i in np.flatnonzero(by_z)})
    return dict(frames=totals,site_classes=classes,classes=len(nonzero),support=distribution(parents))


def publish(work,out):
    prior,guard,drops = audit_inputs()
    native = Census(work)
    release = work/'release'
    release.mkdir()
    for k in ARMS:
        (release/k).mkdir()
    data = read_train(release,native,prior,drops)
    arms,eligible,policy = factors(data)
    summary = describe(native,data,arms,eligible)
    variants,trace,index = emit(release,out,data,arms,eligible)
    receipt = dict(protocol='F3R-curated-v1',guard=GUARD,integrity=guard['integrity'],inputs=data['inputs'],
        removed=data['removed'],variants=variants,index=index,trace=trace,policy=policy,summary=summary,
        sources=data['source'],order=TRAIN,strict_additional=int(data['strict'].sum()),seed=SEED,peak_cuts=BANDS,
        quantile_levels=[0,.01,.1,.5,.9,.99,1],draw=dict(base=315276,eligible=132598,replay=65536,protected=229325,
        other=438439,epoch_samples=1048576),python=platform.python_version(),numpy=np.__version__,ase=ase.__version__,
        compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),flags=native.flags,
        source={p.name:digest(p) for p in (Path(__file__),Path(__file__).with_suffix('.cpp'))})
    path = release/'curation.json'
    path.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False,indent=2)+'\n')
    signature = digest(path)
    (release/'curation.sha256').write_text(signature+'  curation.json\n')
    for path in release.rglob('*'):
        if path.is_file():
            path.chmod(0o400)
    for k in ARMS:
        (release/k).chmod(0o500)
    release.rename(out)
    out.chmod(0o500)
    print(signature,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    out = p.parse_args().out.resolve()
    require(out.parent==CACHE and out.name.startswith('loup-f3r-curated-v1') and not out.exists(),'need fresh output')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=int(os.environ['OMP_NUM_THREADS'])<=6 and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1' and shutil.disk_usage(CACHE).free>14*(1<<30),
            'require CPU only, limited OpenMP/BLAS and 14 GiB available')
    in_workspace(publish,out,base=AUDIT)


if __name__=='__main__':
    main()
