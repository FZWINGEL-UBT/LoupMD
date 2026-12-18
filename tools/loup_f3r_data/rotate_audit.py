#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Certify signed F/T *realized TRAIN draws*. No generator or trainer imports."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

HOME=Path('/mnt/homes/zwingel')
ROOT=HOME/'loup-f3r-rotate-proof'
DEST=HOME/'loup-f3r-rotate-audit-v1'
M5=HOME/'loup-f3r-scale-v1'
G='f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6'
ADMISSION='e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a'
HISTORICAL='161426b2af3afeef79daa7125f70ee8d2dbf9ed05a177f413dcf428d8349807b'
CONTROL='235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199'
SEEDS=(42,43,44)
MODES='FT'
BLOCKS=('matpes','ordinary','add3','add5','protected_static','protected_dynamics')
CPP=Path(__file__).with_suffix('.cpp')
TEST=CPP.with_name('rotate_audit.test.cpp')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(1<<20):
            h.update(data)
    return h.hexdigest()


def pinned(path,digest):
    require(path.resolve()==path and sha(path)==digest,('identity drift',path))
    return path


def read(path,digest):
    return json.loads(pinned(path,digest).read_text())


def inputs(pin):
    p=read(ROOT/'proof.json',pin)
    a=read(HOME/'loup-f3r-scale-audit-v1/audit.json',ADMISSION)
    g=read(HOME/'loup-f3r-curated-v1/curation.json',G)
    m=read(M5/'manifest.json',a['manifest_sha256'])
    old=read(HOME/'loup-f3r-scale-e24/prepared.json',HISTORICAL)
    require(p['boundary']==old['boundary']==ADMISSION and p['control']==old['control']==CONTROL and
            p['primary']==HISTORICAL and p['curation']==a['G_sha256']==m['G_sha256']==old['curation']==G and
            p['release']==a['manifest_sha256']==old['release'] and a['index_sha256']==m['files']['index.csv']['sha256'] and
            p['corpus']==old['audit_source'] and p['epochs']==72 and p['period']==24 and p['parents']==1474556 and
            p['triplets']==1073202 and p['eligible']=={'F':1474560,'T':4137311},'unrecognized signed preflight')
    require(p['args'][1:4]==[str(HOME/'loup-f3r-curated-v1'),str(M5),str(ROOT)] and p['args'][-1]=='72',
            'different replay roots')
    require(p['orders'].keys()=={f'{arm}-{seed}.bin' for arm in MODES for seed in SEEDS},'missing stream')
    names=['matpes.xyz','ordinary.xyz','add3.xyz','add5.xyz','protected.xyz']
    with pinned(ROOT/'capacity.csv',p['census']).open() as f:
        census=list(csv.DictReader(f))
    require(len(census)==5 and {r['path']:int(r['frames']) for r in census}==
            {str(M5/k):m['files'][k]['frames'] for k in names},'different parsed corpus')
    require(m['tiers']['5M']['omat_order']==names[1:] and sum(int(r['atoms']) for r in census)==m['tiers']['5M']['atoms'],
            'different head order or sites')
    for name in ('draw','uptake','hist'):
        pinned(ROOT/f'rotate_{name}.csv',p[name])
    pinned(ROOT/'rotate_input.bin',p['input'])
    pinned(ROOT/'rotate_draw',p['binary'])
    for file in p['orders']:
        path=ROOT/file
        require(path.resolve()==path and path.stat().st_size==72*1048576*4,'invalid ordered TRAIN IDs')
    return p,g,m


def compare(actual,reference,fields_missing=()):
    """Strictly compare every reported value, not just endpoint totals."""
    with actual.open() as f,reference.open() as g:
        ours=csv.DictReader(f)
        theirs=csv.DictReader(g)
        require(set(ours.fieldnames)==set(theirs.fieldnames)-set(fields_missing),'unexpected preflight schema')
        n=0
        for n,(a,b) in enumerate(zip(ours,theirs,strict=True),1):
            for k,v in a.items():
                require(v==b[k],('preflight mismatch',reference.name,n,k,v,b[k]))
    require(n>0,'empty comparison')
    return n


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def exposure(directory):
    mass=rows(directory/'mass.csv')
    epoch=rows(directory/'epochs.csv')
    by={(r['mode'],int(r['seed']),int(r['epoch'])):r for r in epoch}
    require(len(by)==len(epoch)==432 and len(mass)==432*len(BLOCKS),'missing exposures')
    result={}
    for seed in SEEDS:
        for e in range(1,73):
            f,t=by['F',seed,e],by['T',seed,e]
            require(all(f[k]==t[k] for k in ('slot_fnv','parent_fnv','low_fnv','atoms','max_batch_atoms','unique_ordinary_parents'))
                    and (f['draw']==t['draw'])==(e<=3) and (f['uid_fnv']==t['uid_fnv'])==(e<=3),
                    ('different fixed slot or missing intervention',seed,e))
        for mode in MODES:
            out={}
            active=defaultdict(Counter)
            for row in mass:
                if row['mode']!=mode or int(row['seed'])!=seed:
                    continue
                block=row['block']
                stats=active[block]
                for field in ('frames','atoms','low','high','first_frames'):
                    stats[field]+=int(row[field])
                for field in ('sum_w','sum_nw'):
                    stats[field]+=float(row[field])
                require(stats['first_frames']==int(row['unique_frames']),'cumulative UID mismatch')
                e=int(row['epoch'])
                if e in (24,72) and block==BLOCKS[-1]:
                    require(active.keys()==set(BLOCKS),'missing mass stratum')
                    total=Counter()
                    for counter in active.values():
                        total.update(counter)
                    require(total['atoms']==int(by[mode,seed,e]['atoms']) and total['frames']==e*1048576 and
                            total['first_frames']==int(by[mode,seed,e]['unique_frames']),'endpoint dose')
                    out[str(e)]=dict(total=dict(total),blocks={k:dict(v) for k,v in active.items()})
            result[f'{mode}-{seed}']=out
    return result


def publish(pin):
    p,g,m=inputs(pin)
    require(len(g['removed'])==6,'G exclusions')
    with TemporaryDirectory(dir=HOME) as tmp:
        directory=Path(tmp)
        env=dict(os.environ,TMPDIR=tmp,XDG_CACHE_HOME=tmp,HOME=tmp)
        def run(*cmd,**kwargs):
            return subprocess.run(cmd,check=True,cwd=tmp,env=env,**kwargs)
        flags=('g++','-std=c++17','-O3','-ffp-contract=off')
        run(*flags,TEST,'-lcrypto','-o','edge')
        run('./edge')
        run(*flags,CPP,'-lcrypto','-o','verify')
        witness=run('./verify',HOME,ROOT,*(r['uid'] for r in g['removed']),stdout=subprocess.PIPE,text=True)
        hashes={}
        pop=None
        for line in witness.stdout.splitlines():
            name,*v=line.split(',')
            if name=='population':
                pop=list(map(int,v))
            else:
                require(len(v)==1 and name not in hashes,'ambiguous input commitment')
                hashes[name]=v[0]
        require(hashes==dict(p['orders'],frames=m['frames_sha256'],curated=g['index']['sha256'],
                             input=p['input'],index=m['files']['index.csv']['sha256']),'ordered stream or index digest changed')
        require(pop and len(pop)==12,'missing population')
        masked,masked_parents=pop[:2]
        sizes,shared=pop[2:7],pop[7:]
        counts={}
        for key,file,extra in [('draw','epochs',('edges','max_batch_edges')),('uptake','mass',('rare','edges')),('hist','visits',())]:
            counts[key]=compare(directory/(file+'.csv'),ROOT/f'rotate_{key}.csv',extra)
        totals=exposure(directory)
        strata=directory/'strata.csv'
        evidence=rows(strata)
        require(len(evidence)==45 and all(int(r['T_all_equal_F24'])==p['triplets'] for r in evidence
                if r['epoch']=='72' and r['k']=='3'),'triplet matching')
        target=directory/'publish'
        target.mkdir()
        report=dict(scope='Signed TRAIN CPU preflight; not a fit certificate. Exact visits, not reweighting or independent DFT samples.',
                    preflight_sha256=pin,manifest_sha256=p['release'],primary_audit_sha256=ADMISSION,curation_sha256=G,
                    orders=p['orders'],epochs=72,period=24,parents=p['parents'],triplets=p['triplets'],eligible=p['eligible'],
                    masked_additions=masked,masked_parents=masked_parents,parents_by_T_arity=dict(enumerate(sizes,1)),
                    parents_also_in_protected_by_T_arity=dict(enumerate(shared,1)),
                    slots_checked=6*72*1048576,triplet_configurations_per_seed=p['triplets']*3,
                    independent_inputs=hashes,compared_rows=counts,preflight_tables={k:p[k] for k in counts},
                    code_sha256={f.name:sha(f) for f in (Path(__file__),CPP,TEST,directory/'verify')},
                    strata_sha256=sha(strata),exposures=totals)
        strata.rename(target/'strata.csv')
        (target/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        target.rename(DEST)
    print('Population',pop,'tables',counts,flush=True)
    for key,v in totals.items():
        print(key,*(v[ep]['total'] for ep in ('24','72')),flush=True)
    print('Independent parent proof',sha(DEST/'audit.json'),report['strata_sha256'],flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('preflight_sha256')
    options=arg.parse_args()
    os.umask(0o077)
    require(not DEST.exists() and sys.byteorder=='little' and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            os.environ.get('OMP_NUM_THREADS')=='1','fresh CPU-only proof')
    publish(options.preflight_sha256)
