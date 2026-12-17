#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent TRAIN-key map for the scale audit, never an acquisition list."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np

import scale_boundary as b
from scale_boundary import require,sha,pinned,load

HOME=Path('/mnt/homes/zwingel')
PIN='670bdbbcdec803feb0224dcb5407b76598813792a90c9aed0598e6ea41b82456'
SIDECARS='loup-f-million/data/tmp'
MAP=np.dtype([('pid','<u4'),('sites','u1'),('peak','<f8')])
STRIDE=10000


def slot(ids,name,key):
    require(name in ids and key.isdecimal() and str(int(key))==key and 0<=int(key)<STRIDE,'unknown/noncanonical TRAIN key')
    return STRIDE*ids[name]+int(key)


def claim(slots,index,pid,n,peak):
    r=slots[index]
    require(r['pid']==pid and r['sites']==n and abs(r['peak']-peak)<1e-8,'unknown, repeated or mismatched TRAIN key')
    r['pid']=0


def manifest():
    return json.loads(pinned(HOME/b.BASE/'boundary.json',PIN).read_text())


def sources(meta):
    members=json.loads(pinned(HOME/'loup-f-million/data/members.json',b.MEMBERS).read_text())
    banned=meta['banned_members']
    blacklist=set(banned.values())
    for name,r in members.items():
        source=r['calc_id']
        require(name==Path(name).name and r['member'] not in banned and r['sha256'] not in blacklist and
                r['split']=='train' and r['sampling_K'] in (300,500,1000) and source==f"rattled-{r['sampling_K']}-subsampled"
                and r['url']==b.acquire.lock.BASE+source+'.tar.gz' and r['member'].startswith(source+'/db_'),name)
    return members,{name:i for i,name in enumerate(sorted(members))}


def build(dest):
    meta=manifest()
    members,ids=sources(meta)
    allowed=load(HOME,PIN)
    hard=json.loads(pinned(HOME/b.BASE/'hard.json',meta['hard_sha256']).read_text())
    veto={name:set(hard[name]) for name in ('parents','forms','g_dynamic','stems','benchmark_ids')}
    require(len(veto['benchmark_ids'])==214722 and veto['benchmark_ids']<=veto['parents'] and
            len(veto['stems'])==254 and sum(map(len,meta['locked_keys'].values()))==2100,'boundary')
    del hard
    # Verify an exact witness in the pre-existing G ledger for every authorization.
    available={}
    used=set()
    old=HOME/'loup-f3r-integrity/v1/frames.csv'
    with pinned(old,b.INDEX).open() as f:
        rows=csv.reader(f)
        next(rows)
        for r in rows:
            if r[5] not in ids:
                continue
            code=slot(ids,r[5],r[6])
            used.add(code)
            p=r[8]
            if p not in allowed:
                continue
            form,n,stem,tag=allowed[p]
            require(p not in veto['parents'] and p not in veto['g_dynamic'] and form not in veto['forms'] and
                    stem not in veto['stems'] and (form,n,stem)==(r[9],int(float(r[20])),r[13]) and
                    b.identity(r[7],p,form,n,stem,tag),'invalid parent witness')
            available[int(p[3:])]=n
    require(len(available)==len(allowed) and len(used)==1638349,'incomplete G join')
    del allowed,veto
    parent_counts=Counter()
    stats=Counter()
    table=np.zeros(STRIDE*len(members),dtype=MAP)
    digest=hashlib.sha256()
    for name,i in ids.items():
        raw=(HOME/SIDECARS/(name+'.pkl')).read_bytes()
        digest.update(f'{name} {hashlib.sha256(raw).hexdigest()}\n'.encode())
        pin,groups=b.CensusReader(BytesIO(raw)).load()
        require(pin==members[name]['sha256'],'sidecar source pin')
        for (pid,z),entries in groups.items():
            if available.get(pid)!=len(z):
                continue
            for key,peak in entries:
                idx=STRIDE*i+key
                require(0<=key<STRIDE,'unaddressable TRAIN key')
                if idx in used or not 0<=peak<=50:
                    continue
                table[idx]=(pid,len(z),peak)
                parent_counts[pid]+=1
                stats[members[name]['sampling_K']]+=1
    require(digest.hexdigest()=='59f5874abc12a262073246bb4f13115971802bd788c56696544376a3116df0fb','changed historical sidecars')
    require(np.count_nonzero(table['pid'])==sum(parent_counts.values()),'sidecar key collision')
    path=dest/'private.npy'
    with path.open('xb') as f:
        np.save(f,table,allow_pickle=False)
    receipt=dict(boundary_sha256=PIN,script_sha256=sha(Path(__file__)),private_sha256=sha(path),sidecars_sha256=digest.hexdigest(),
                 active=meta['active'],G_sha256=b.G,hard_counts=meta['hard_counts'],waterfall=meta['waterfall'],
                 parents_sha256=meta['parents_sha256'],hard_sha256=meta['hard_sha256'],producer_sha256=meta['script_sha256'],
                 source_members=len(members),seats_by_temperature=stats,parents_with_indexed_matches=len(parent_counts),
                 keys_at_parent_cap={k:sum(min(n,k) for n in parent_counts.values()) for k in (1,2,3,4,5,8,10)},
                 scope='Metadata-only provisional seats before UID, composition, geometry, label or downstream checks.')
    with (dest/'scale_boundary.json').open('x') as out:
        out.write(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    print(receipt,sha(dest/'scale_boundary.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',type=Path)
    stage=p.parse_args().stage.resolve()
    require(stage.is_relative_to(HOME) and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1','CPU only')
    build(stage)
