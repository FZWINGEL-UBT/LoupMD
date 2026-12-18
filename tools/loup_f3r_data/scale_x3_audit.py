#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent exact suffix substitution proof for the separate X3 control.

Compose signed component proofs; no new candidate draws, archive reads,
relabeling, or held labels. All positions are zero-based and per head.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import struct
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import scale_validate as static
import scale_dynamic_audit as dynamic
from scale_validate import HOME,PIN,OVERLAY,body,b,pinned,sha,keys,require,load_overlay

PRIMARY='e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a'
DYNAMIC='fbbf8a2958bc1b6f972daa955ff5d8c503cb6a75abbef86e146fe269478767b1'
RELEASE=HOME/'loup-f3r-x3-v1'
OUTPUT=HOME/'loup-f3r-x3-audit-v1'
MP,FIRST,ADD,LAST=315276,1474560,980839,229325
PREFIX='add3_prefix.xyz'
ORDER=('matpes.xyz','ordinary.xyz',PREFIX,'dynamic.xyz','protected.xyz')


def components(pin):
    p=json.loads(pinned(static.OUTPUT/'audit.json',PRIMARY).read_text())
    d=json.loads(pinned(dynamic.OUTPUT/'audit.json',DYNAMIC).read_text())
    m=json.loads(pinned(RELEASE/'manifest.json',pin).read_text())
    require(RELEASE.resolve()==RELEASE and m['primary_audit_sha256']==d['primary_audit_sha256']==PRIMARY and
            m['dynamic_audit_sha256']==DYNAMIC and m['primary_manifest_sha256']==d['primary_manifest_sha256']==p['manifest_sha256']
            and m['dynamic_release_sha256']==d['release_sha256'] and m['G_sha256']==p['G_sha256']==b.G and
            m['boundary_sha256']==d['boundary_sha256']==p['boundary_sha256']==PIN and
            m['overlay_sha256']==d['overlay_sha256']==p['overlay_sha256']==OVERLAY,'unrecognized X3 parents')
    st=static.paths(p['manifest_sha256'])
    dy=json.loads(pinned(dynamic.RELEASE/'release.json',d['release_sha256']).read_text())
    require(d['frames']==dy['frames']==83971 and d['frames']==d['trajectories']==m['substitutions'] and
            m['frames']==3000000 and m['head_frames']=={'matpes':MP,'omat24':FIRST+ADD+LAST} and
            m['omat_order']==list(ORDER[1:]),'not the complete signed tranche')
    return m,st,dy,d


def span(row,name,n,start,source):
    require(row['file']==name and row['head']==('matpes' if name=='matpes.xyz' else 'omat24') and
            int(row['start'])==start and int(row['frames'])==n and int(row['source_frame'])==0 and
            row['source']==str(source.relative_to(HOME)),'wrong slot, head, block or origin')


def prefix_hash(source,length):
    digest=hashlib.sha256()
    with source.open('rb') as f:
        while length:
            data=f.read(min(length,4<<20))
            require(data,'short static input')
            digest.update(data)
            length-=len(data)
        require(f.read(1),'not a proper prefix')
    return digest.hexdigest()


def payloads(m,st,dy,n):
    files=m['files']
    require(set(files)==set(ORDER)|{'index.csv'},'unexpected X3 files')
    with pinned(RELEASE/'index.csv',files['index.csv']['sha256']).open() as f:
        parts=list(csv.DictReader(f))
    require(len(parts)==5,'expected exactly five segments')
    starts=(0,0,FIRST,FIRST+ADD-n,FIRST+ADD)
    sizes=(MP,FIRST,ADD-n,n,LAST)
    for r,name,start,size in zip(parts,ORDER,starts,sizes,strict=True):
        output=RELEASE/name
        source=dynamic.RELEASE/name if name=='dynamic.xyz' else static.RELEASE/('add3.xyz' if name==PREFIX else name)
        span(r,name,size,start,source)
        info=files[name]
        if name==PREFIX:
            require(output.resolve()==output,'prefix alias')
            expected=prefix_hash(source,output.stat().st_size)
        else:
            require(output.resolve()==source.resolve(),'unexpected component target')
            expected=(dy if name=='dynamic.xyz' else st)['files'][name]['sha256']
        require(sha(output)==expected==info['sha256']==r['sha256'] and info['frames']==size and
                output.stat().st_size==info['bytes']==int(r['bytes']),('bytes or weight change',name))
    return files[PREFIX]['bytes']


class Sequence:
    def __init__(self):
        self.uid=hashlib.sha256()
        self.weight=hashlib.sha256()
        self.n=0

    def append(self,r):
        self.uid.update((r[3]+'\n').encode())
        self.weight.update(struct.pack('<f',float(r[12])))
        self.n+=1

    def report(self):
        return dict(frames=self.n,uid_lines_sha256=self.uid.hexdigest(),weight_f32le_sha256=self.weight.hexdigest())


def profile(stats,r):
    stats['frames']+=1
    stats['atoms']+=int(r[7])
    stats['low_sites']+=int(r[21])
    stats['high_sites']+=int(r[22])
    stats['above64']+=int(r[7])>64
    stats['downweighted']+=float(r[12])<1


def support(formulas):
    elements=set()
    pairs=set()
    for form in formulas:
        syms=re.findall(r'[A-Z][a-z]?',form)
        elements.update(syms)
        for a in syms:
            for b in syms:
                pairs.add((a,b))
    return elements,pairs


def panels():
    with pinned(HOME/'loup-f-million/data/tmp/boundary.pkl',b.PANEL).open('rb') as f:
        _,hold,_,_=b.CensusReader(f).load()
    rows=[*hold['long120','omat24'],*hold['long120','matpes']]
    require(len(rows)==3584,'panel identities')
    return {r[2] for r in rows}


def compare(st,dy,d):
    worker=b.prospective(HOME,PIN)
    denied=load_overlay(OVERLAY)
    long120=panels()
    require(long120<=worker.hard['forms'],'panel closure')
    additions=set()
    new_parents=set()
    new_forms=set()
    repeated=set()
    old_parents=set()
    old_forms=set()
    old=Sequence()
    x3=Sequence()
    m3=Sequence()
    lost,inserted,kept=Counter(),Counter(),Counter()
    N=d['frames']
    cutoff=ADD-N
    def accept(r,static_only):
        uid,p,form,family=r[3:7]
        tag=b.acquire.TAG.match(uid)
        require(tag and uid not in additions and form not in denied and form not in long120,'blocked UID or formula')
        additions.add(uid)
        relation=worker.reason(uid,p,form,int(r[7]),family.partition(':')[0],tag[1],r[15])
        if relation=='repeat':
            repeated.add(p)
        else:
            require(not static_only and relation=='novel','unauthorized addition')
            new_parents.add(p)
            new_forms.add(form)
        x3.append(r)
    def preserved(r):
        old.append(r)
        x3.append(r)
        m3.append(r)
        old_parents.add(r[4])
        old_forms.add(r[5])
    with pinned(static.RELEASE/'index.csv',st['files']['index.csv']['sha256']).open() as f:
        next(f)
        for _ in range(FIRST):
            preserved(next(f).split(',',17))
        prefix_bytes=0
        for i in range(ADD):
            r=next(f).split(',')
            require(int(r[0])==FIRST+i and r[24]=='add3.xyz','misaligned M3 component')
            m3.append(r)
            if i<cutoff:
                accept(r,True)
                profile(kept,r)
                prefix_bytes+=int(r[20])
            else:
                profile(lost,r)
        with pinned(dynamic.RELEASE/'index.csv',dy['files']['index.csv']['sha256']).open() as dyn:
            next(dyn)
            for j,line in enumerate(dyn):
                r=line.split(',')
                require(r[24]=='dynamic.xyz' and int(r[0])==j and x3.n==FIRST+cutoff+j,'wrong replacement slot')
                accept(r,False)
                profile(inserted,r)
        require(inserted['frames']==lost['frames']==N,'different suffix length')
        for _ in range(static.XYZ['add5.xyz']):
            next(f)
        for _ in range(LAST):
            preserved(next(f).split(',',17))
        require(not f.read(1),'incomplete static projection')
    require(old.n==FIRST+LAST and x3.n==m3.n==3_000_000-MP and
            old.weight.hexdigest()==st['G']['omat24']['weight_f32le_sha256'],'G weight/order drift')
    require(len(additions)==ADD and repeated<=old_parents and not new_forms&old_forms and not new_parents&old_parents and
            len(new_parents)==d['novel'] and len(new_forms)==d['novel_formulas'],'changed support')
    g_elements,g_pairs=support(old_forms)
    elements,pairs=support(new_forms)
    require(not elements-g_elements,'new vocabulary')
    after={k:st['tiers']['3M'][k]+inserted[k]-lost[k] for k in ('frames','atoms','low_sites','high_sites')}
    result=dict(added=ADD,substituted=N,start=FIRST+cutoff,end_exclusive=FIRST+ADD,retained_additions=kept,
                removed=lost,inserted=inserted,omat24_G=old.report(),omat24_M3=m3.report(),omat24_X3=x3.report(),
                matpes=st['G']['matpes'],totals=after,new_parents=len(new_parents),new_formulas=len(new_forms),
                new_long120_formulas=len(new_forms&long120),G_omat_parents=len(old_parents),G_omat_formulas=len(old_forms),
                active_repeat_parents=len(repeated),G_omat_elements=len(g_elements),G_omat_ordered_copresence=len(g_pairs),
                new_ordered_copresence=len(pairs-g_pairs),lost_parents=0,lost_formulas=0)
    return prefix_bytes,new_forms,result


def audit(pin):
    m,st,dy,d=components(pin)
    with ThreadPoolExecutor(1) as pool:
        check=pool.submit(payloads,m,st,dy,d['frames'])
        size,new,stats=compare(st,dy,d)
        require(size==check.result(),'prefix cuts into a frame or wrong prefix length')
    c=m['coverage']
    require(c['x3']==stats['totals'] and c['m3_omat_parents']==stats['G_omat_parents'] and
            c['x3_omat_parents']==stats['G_omat_parents']+stats['new_parents'] and
            c['new_formulas']==stats['new_formulas'] and c['x3_trajectories']-c['m3_trajectories']==stats['substituted'],
            'changed X3 support')
    with TemporaryDirectory(dir=HOME) as tmp:
        stage=Path(tmp)/OUTPUT.name
        stage.mkdir()
        path=stage/'new_formulas.txt'
        path.write_text(''.join(f+'\n' for f in sorted(new)))
        report=dict(scope='X3: matched frame count and G order, not matched site mass or chemistry.',
                    manifest_sha256=pin,G_sha256=b.G,boundary_sha256=PIN,overlay_sha256=OVERLAY,
                    primary_audit_sha256=PRIMARY,primary_manifest_sha256=m['primary_manifest_sha256'],
                    dynamic_audit_sha256=DYNAMIC,dynamic_release_sha256=m['dynamic_release_sha256'],
                    script_sha256=sha(Path(__file__)),new_formulas_sha256=sha(path),**stats)
        (stage/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
        stage.rename(OUTPUT)
    print('X3',stats,flush=True)
    print('Independent X3 proof',sha(OUTPUT/'audit.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest_sha256')
    args=p.parse_args()
    os.umask(0o077)
    require(not OUTPUT.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1','fresh CPU-only proof')
    audit(args.manifest_sha256)
