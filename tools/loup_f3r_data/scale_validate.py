#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent, fail-closed admission audit of the actual scale release.

No import from the scan, draw, assembly, training or evaluation pipelines.
Run CPU-only after scale_keys.py, scale_body.py and immutable publication.
"""
import argparse
import csv
import hashlib
import json
import mmap
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import scale_body as body
import scale_keys as keys
import scale_sample as sample
from scale_keys import HOME,PIN,manifest,sources,require,sha,pinned,load,b
from scale_overlay import load_overlay

OVERLAY='3e9a5a7623232b9b1a74cba08dad20c09adda86becde883cfc3d6ecfea83cae6'
KEYS='bd00037c37499a2208e5ca50cb01beafe49acfafff3d1361988535a43670f847'
DRAW='01921f9c832127c7b571b2e17a80918923cd874a47fb3347f06aef07f5e467be'
RELEASE=HOME/'loup-f3r-scale-v1'
OUTPUT=HOME/'loup-f3r-scale-audit-v1'
XYZ={'ordinary.xyz':1474560,'add3.xyz':980839,'add5.xyz':2000000,'protected.xyz':229325}
FIELDS=('frame shard key uid parent reduced_formula family sites peak_eVA min_A volume_A3_per_atom '
        'reciprocal_max weight raw_mic_sha256 frame_sha256 trajectory step source edition '
        'byte_offset bytes low_sites high_sites raw_row_sha256 file drift_eVA max_abs_stress_eVA3').split()


def paths(digest):
    require(RELEASE.resolve()==RELEASE,'release alias')
    meta=json.loads(pinned(RELEASE/'manifest.json',digest).read_text())
    # The producer's original draw sorted integer temperatures numerically;
    # after JSON parsing the same keys would be sorted lexicographically.
    draw=meta['draw'].copy()
    for arm in ('M3','M5'):
        draw[arm]=dict(draw[arm],temperatures={int(k):v for k,v in draw[arm]['temperatures'].items()})
    require(meta['G_sha256']==b.G and meta['boundary_sha256']==PIN and meta['overlay_sha256']==OVERLAY and
            meta['frames_sha256']==b.INDEX and meta['members_sha256']==b.MEMBERS and
            meta['draw_sha256']==DRAW and hashlib.sha256((json.dumps(
                draw,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()==DRAW,'unknown partition')
    counts={**XYZ,'matpes.xyz':315276,'index.csv':sum(XYZ.values())}
    require(meta['files'].keys()==counts.keys(),'unexpected release layout')
    for name,n in counts.items():
        path=RELEASE/name
        info=meta['files'][name]
        expected=path if name!='matpes.xyz' else body.G/'G/matpes.xyz'
        require(path.resolve()==expected and path.stat().st_size==info['bytes'] and n==info['frames'],'path/count drift')
    return meta


def original_bytes(meta):
    G=json.loads(pinned(body.G/'curation.json',b.G).read_text())['variants']['G']
    require(sha(RELEASE/'matpes.xyz')==G['matpes']['sha256']==meta['files']['matpes.xyz']['sha256'],'MatPES drift')
    combined=hashlib.sha256()
    for name in ('ordinary.xyz','protected.xyz'):
        h=hashlib.sha256()
        with (RELEASE/name).open('rb') as f:
            while block:=f.read(4<<20):
                combined.update(block)
                h.update(block)
        require(h.hexdigest()==meta['files'][name]['sha256'],'G slice SHA')
    require(combined.hexdigest()==G['omat24']['sha256'],'G slice order or payload changed')
    return G


def scan_bodies(pool,meta):
    path=RELEASE/'index.csv'
    jobs={}
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as index:
        for name,n in XYZ.items():
            if not name.startswith('add'):
                continue
            first=index.find(b','+name.encode()+b',')
            start=index.rfind(b'\n',0,first)+1
            require(first>0 and start>0,'missing addition block')
            jobs[name]=pool.submit(body.scan,RELEASE/name,path,start,n,1,[],meta['files'][name]['sha256'])
    return jobs


def initial(guard,active_pin):
    keys_meta=json.loads(pinned(Path('scale_boundary.json'),KEYS).read_text())
    require(keys_meta['script_sha256']==sha(Path(keys.__file__)) and keys_meta['boundary_sha256']==PIN,'key protocol')
    table=np.load(pinned(Path('private.npy'),keys_meta['private_sha256']),allow_pickle=False)
    require(table.dtype==keys.MAP and len(table)==keys.STRIDE*1408,'wrong key map')
    hard=json.loads(pinned(HOME/b.BASE/'hard.json',guard['hard_sha256']).read_text())
    uids=set(hard['uids'])|set(hard['trajectories'])
    mic={bytes.fromhex(v) for v in hard['mic']}
    denied=set(hard['forms'])|load_overlay(OVERLAY)
    del hard
    old=json.loads(pinned(Path('active.json'),active_pin).read_text())
    require(old['code']==body.pins() and old['G_sha256']==b.G and old['frames_sha256']==b.INDEX,'G signature provenance')
    cache=pinned(Path('active.mic'),old['serialized_sha256'])
    require(cache.stat().st_size==2019161*32,'truncated G signatures')
    raw=cache.read_bytes()
    mic.update(raw[i:i+32] for i in range(0,len(raw),32))
    with pinned(body.OLD,b.INDEX).open() as f:
        next(f)
        for line in f:
            r=line.split(',',17)
            uids.add(r[7])
            mic.add(bytes.fromhex(r[16]))
    return table,load(HOME,PIN),denied,uids,mic


def unique(uids,mic,uid,raw,serialized):
    require(uid not in uids and raw not in mic and serialized not in mic,'UID or geometry reused')
    uids.add(uid)
    mic.add(raw)
    if raw!=serialized:
        mic.add(serialized)


def check_G(row,prior):
    # The original G file hashes plus exact frame hash, key, UID and sequence
    # bind each ledger span to its retained unweighted DFT labels.
    require(row[1:7]==prior[5:11] and row[13:17]==prior[16:18]+prior[14:16] and row[20]==prior[19]
            and row[23]=='' and row[12]==prior[36] and row[8]==prior[30] and row[25]==prior[33] and
            row[26]==prior[28] and row[9:12]==[prior[23],prior[21],prior[22]] and
            int(row[7])==float(prior[20]) and int(row[21])==float(prior[34]) and int(row[22])==float(prior[35]),
            ('prior trace changed',row[0]))


def addition(row,allowed,denied,members,ids,table):
    uid,p,form,family=row[3:7]
    tag=b.acquire.TAG.match(uid)
    n=int(row[7])
    require(tag and uid.startswith(p+'_') and form not in denied and
            allowed.get(p)==(form,n,family.partition(':')[0],tag[1]),'new or restricted lineage')
    name=row[1].removeprefix(sample.RAW)
    require(row[1]==sample.RAW+name and name in members and row[18]=='241018' and row[17]==members[name]['calc_id']
            and '_'+row[17]+'_' in uid and row[15]==uid and not row[16] and re.fullmatch('[a-f0-9]{64}',row[23]),
            'unapproved member, task or trajectory')
    peak=float(row[8])
    keys.claim(table,keys.slot(ids,name,row[2]),int(p[3:]),n,peak)
    return members[name]['sampling_K'],peak


def verify_index(meta,jobs,guard,active_pin):
    members,ids=sources(guard)
    table,allowed,denied,uids,mic=initial(guard,active_pin)
    samples={}
    parents=Counter()
    formulas=set()
    temps=Counter()
    tiers={}
    rounded=atoms=0
    path=pinned(RELEASE/'index.csv',meta['files']['index.csv']['sha256'])
    with path.open() as f,body.OLD.open() as original:
        require(next(f).strip().split(',')==FIELDS,'schema')
        g=csv.reader(original)
        next(g)
        for _ in range(315282):
            next(g)
        index=0
        for name,count in XYZ.items():
            offset=0
            signatures=jobs[name].result() if name in jobs else None
            for i in range(count):
                row=next(f).rstrip('\n').split(',')
                require(len(row)==len(FIELDS) and int(row[0])==index and row[24]==name and int(row[19])==offset,
                        ('ordinal, span or file mismatch',index))
                index+=1
                offset+=int(row[20])
                if signatures is None:
                    old=next(g)
                    check_G(row,old)
                    static=row[1] in members
                    require(row[18]==('241018' if static else '251210') and
                            row[17]==(members[row[1]]['calc_id'] if static else old[12]),'G source mismatch')
                    continue
                k,peak=addition(row,allowed,denied,members,ids,table)
                real=bytes(signatures[32*i:32*i+32])
                raw=bytes.fromhex(row[13])
                require(len(raw)==32,'missing raw MIC')
                unique(uids,mic,row[3],raw,real)
                rounded+=raw!=real
                sample.accumulate(samples,row,k,peak)
                parents[row[4]]+=1
                formulas.add(row[5])
                temps[k]+=1
                atoms+=int(row[7])
            require(offset==meta['files'][name]['bytes'],'spans do not tile file')
            print('Checked release index',name,index,flush=True)
            if signatures is None:
                continue
            tier=name[3]+'M'
            draw=meta['draw']['M'+name[3]]
            n=sum(temps.values())
            exposures=Counter(parents.values())
            signed=meta['tiers'][tier]
            require(signed['omat_order']==[k for k in XYZ if tier=='5M' or k!='add5.xyz'] and
                    signed['frames']==2019161+n==int(name[3])*1000000 and signed['additions']==n==draw['frames'] and
                    signed['new_formulas']==signed['new_parents']==0 and len(parents)==draw['parents'] and
                    max(exposures)<=(1 if tier=='3M' else 4) and draw['atoms']==atoms and
                    {str(k):v for k,v in temps.items()}==draw['temperatures'],'tier draw or exposure mismatch')
            tiers[tier]=dict(added=n,parents=len(parents),formulas=len(formulas),new_parents=0,new_formulas=0,
                             added_atoms=atoms,temperatures=dict(temps),parent_exposures=dict(exposures),
                             raw_vs_serialized_signature_differences=rounded)
        require(not f.read(1) and next(g,None) is None,'trailing records')
    return tiers,samples,members


def audit(digest,active_pin):
    meta=paths(digest)
    guard=manifest()
    with ThreadPoolExecutor(3) as pool:
        jobs=scan_bodies(pool,meta)
        retained=pool.submit(original_bytes,meta)
        tiers,samples,members=verify_index(meta,jobs,guard,active_pin)
        G=retained.result()
    checks=sample.raw_checks(samples,RELEASE,members)
    # Retain exclusion-only signatures privately so a subsequent independent
    # study can reject M5 collisions without parsing the release a second time.
    path=Path('additions.mic')
    with path.open('xb') as f:
        for name in ('add3.xyz','add5.xyz'):
            f.write(jobs[name].result())
    out=dict(protocol='scale-v1-independent',manifest_sha256=digest,G_sha256=b.G,boundary_sha256=PIN,
             overlay_sha256=OVERLAY,draw_sha256=DRAW,keys_sha256=KEYS,active_sha256=active_pin,retained=G,tiers=tiers,
             index_sha256=meta['files']['index.csv']['sha256'],serialized_additions_sha256=sha(path),
             raw_checks=checks,code=body.pins()|
             {p.name:sha(p) for p in (Path(__file__),Path(sample.__file__))},
             scope='New static identities only. Existing G unchanged. All benchmark IDs excluded; one unknown formula.')
    with TemporaryDirectory(dir=HOME) as tmp:
        stage=Path(tmp)/OUTPUT.name
        stage.mkdir()
        (stage/'audit.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
        stage.rename(OUTPUT)
    print(tiers,checks['rows'],checks['max_periodic_residual_A'],flush=True)
    print('Independent release proof',sha(OUTPUT/'audit.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest_sha256')
    p.add_argument('active_sha256')
    args=p.parse_args()
    os.umask(0o077)
    require(not OUTPUT.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1','fresh CPU-only proof')
    audit(args.manifest_sha256,args.active_sha256)
