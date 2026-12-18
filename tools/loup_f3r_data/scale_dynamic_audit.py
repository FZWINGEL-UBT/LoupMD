#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent post-M5 check for a distinct, optional dynamic TRAIN tranche.

Uses only signed identity and TRAIN QA ledgers, primary signatures and the
actual new release. No raw archive reads; no training or inference.
"""
import argparse
import csv
import ctypes as c
import hashlib
import json
import os
import re
from collections import Counter,defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import scale_validate as primary
from scale_validate import body,keys,PIN,OVERLAY,HOME,require,pinned,sha,b,load_overlay

INVENTORY='be8e6a485949cd86a7543284de314ab3ffe2cc557a5a890ca772a17d8ad003dd'
QA='4110be5d8ff1ffd08d0e3b75ff8975d95f75595ae92fab08189a8912e125e5c6'
ARCHIVE=HOME/'loup-f3r-mixed-index-v1'
MATCH=HOME/'loup-f3r-mixed-matches-v1'
CHECKS=HOME/'loup-f3r-mixed-check-v3'
RELEASE=HOME/'loup-f3r-dynamics-v1'
OUTPUT=HOME/'loup-f3r-dynamics-audit-v1'
LIB=Path.cwd()/'scale_dynamic.so'


def origins(guard,inventory):
    pins=json.loads(pinned(Path(__file__).with_name('sources.json'),inventory['sources_sha256']).read_text())['inputs_sha256']
    approved={}
    banned=guard['banned_members']
    for path,pin in pins.items():
        if re.fullmatch(r'loup-f2-data/(?:thermal66|prefix103)/[^/]+/db_[0-9]+\.aselmdb',path):
            member=path.split('/',2)[2]
            source=member.partition('/')[0]
            require(member not in banned and pin not in banned.values() and member not in approved and
                    source in inventory['manifest_sha256'],'unapproved legacy member')
            approved[member]=(path,'241018',source)
    for member,pin in guard['screened_members'].items():
        source=member.split('/')[1]
        require(member==f'train/{source}/train.aselmdb' and member not in banned and pin not in banned.values()
                and source in inventory['manifest_sha256'],'unapproved 251210 member')
        approved[member]=('loup-f2-data/official/'+member,'251210',source)
    require(len(approved)==inventory['members']==266,'member inventory')
    locked={(m,str(k)) for m,v in guard['locked_keys'].items() if m in approved for k in v}
    require(len(locked)==183,'locked key accounting')
    return approved,locked


def provenance(guard):
    inv=json.loads(pinned(ARCHIVE/'inventory.json',INVENTORY).read_text())
    qa=json.loads(pinned(CHECKS/'qa.json',QA).read_text())
    require(inv['boundary_sha256']==qa['boundary_sha256']==PIN and qa['overlay_sha256']==OVERLAY and
            qa['index_sha256']==INVENTORY and qa['nominees_sha256']==inv['nominees_sha256'],'ticket boundary')
    approved,locked=origins(guard,inv)
    with pinned(ARCHIVE/'nominees.csv',inv['nominees_sha256']).open() as f:
        nominees=csv.reader(f)
        fields=next(nominees)
        prior={row[5]:row for row in nominees}
    require(len(prior)==inv['nominees']==143690,'nominee multiplicity')
    with pinned(CHECKS/'tickets.csv',qa['tickets_sha256']).open() as f:
        tickets=list(csv.DictReader(f))
    require(len(tickets)==qa['ticket_count']==83971,'QA inventory')
    for i,r in enumerate(tickets):
        require(r['frame']==str(i) and prior.pop(r['parent'],None)==[r[k] for k in fields],
                'ticket was not uniquely nominated before QA')
    return tickets,approved,locked


def membership(r,t,approved,locked,partition,overlay):
    member=t['shard']
    require((member,r['key']) not in locked and approved.get(member)==(r['shard'],r['edition'],r['source'])
            and r['key'].isdecimal() and str(int(r['key']))==r['key'],'locked or unknown member/key')
    uid,p,form,family=r['uid'],r['parent'],r['reduced_formula'],r['family']
    trajectory,_,step=uid.rpartition('_')
    stem=family.partition(':')[0]
    require(trajectory==r['trajectory'] and step.isdecimal() and int(step)==int(r['step']) and
            '_'+r['source']+'_' in trajectory and stem==t['stem'],'ambiguous trajectory')
    n=int(r['sites'])
    h=partition.hard
    require(form not in overlay and p not in h['benchmark_ids'] and p not in h['g_dynamic'] and
            partition.reason(uid,p,form,n,stem,t['tag'],trajectory)==t['relation'],'partition failure')
    if t['relation']=='novel':
        require(form not in partition.g_forms and p not in partition.g_parents,'not new chemistry')
    else:
        require(t['relation']=='repeat' and partition.allow.get(p)==(form,n,stem,t['tag']),'unauthorized repeat')
    raw=bytes.fromhex(t['raw_mic_sha256'])
    printed=bytes.fromhex(t['serialized_mic_sha256'])
    require(len(raw)==len(printed)==32 and raw.hex() not in h['mic'] and printed.hex() not in h['mic'],
            'restricted geometry')
    return member,raw,printed


class Body:
    def __init__(self):
        self.fn=c.CDLL(str(LIB)).dynamic_frame
        self.fn.argtypes=[c.c_char_p,c.c_char_p]+[c.c_void_p]*4
        self.symbols=body.cstrings(body.chemical_symbols)
        self.stats=(c.c_double*18)()
        self.mic=c.create_string_buffer(32)

    def verify(self,text,r,t):
        x=self.stats
        require(hashlib.sha256(text).hexdigest()==r['frame_sha256']==t['frame_sha256'] and
                b' source=dft sid='+r['uid'].encode()+b' weight=' in text and b'\x00' not in text,
                'wrong serialized identity')
        require(self.fn(text,r['reduced_formula'].encode(),self.symbols,body.covalent_radii.ctypes.data,x,self.mic)==0,
                'unparseable dynamic body')
        require(2<=x[0]<=120 and 3-1e-10<=x[1]<=120+1e-10 and x[2]<=1+1e-12 and x[3]>=.75-1e-12 and
                -30<=x[7]<=5 and x[8]<=2 and x[10]<=50 and x[13]<=.001 and t['scf']=='unknown','dynamic gate')
        for k,key in ((0,'sites'),(1,'volume_A3_per_atom'),(2,'reciprocal_max'),(3,'min_A'),(7,'energy_eV_per_atom'),
                      (8,'max_abs_stress_eVA3'),(10,'peak_eVA'),(13,'drift_eVA'),(14,'low_sites'),(15,'high_sites'),(16,'weight')):
            require(abs(x[k]-float(t[key]))<1e-10 and (k==7 or float(t[key])==float(r[key])),('statistic',key))
        require(x[16]==float(f'{(35/x[10])**1.5 if x[10]>35 else 1.:.9g}'),'wrong dynamic weight')
        return self.mic.raw


def disjoint(proof,novel,forms,raw_keys,uids,trajectories,signatures):
    # Anti-join candidate sets, rather than storing five million training rows.
    with pinned(primary.RELEASE/'index.csv',proof['index_sha256']).open() as f:
        next(f)
        for line in f:
            r=line.split(',',17)
            require(r[3] not in uids and r[15] not in trajectories and r[4] not in novel and r[5] not in forms and
                    (r[1],r[2]) not in raw_keys and bytes.fromhex(r[13]) not in signatures,'M5 cross-link')
    with pinned(body.OLD,b.INDEX).open() as f:
        next(f)
        for line in f:
            r=line.split(',',17)
            if r[2]!='matpes':
                break
            require(r[7] not in uids and bytes.fromhex(r[16]) not in signatures,'MatPES cross-link')
    active=json.loads(pinned(Path('active.json'),proof['active_sha256']).read_text())
    for path,digest in ((Path('active.mic'),active['serialized_sha256']),
                        (Path('additions.mic'),proof['serialized_additions_sha256'])):
        data=pinned(path,digest).read_bytes()
        require(not any(data[i:i+32] in signatures for i in range(0,len(data),32)),'M5 emitted geometry overlap')


def audit(release_sha,proof_sha):
    proof=json.loads(pinned(primary.OUTPUT/'audit.json',proof_sha).read_text())
    require(proof['boundary_sha256']==PIN and proof['overlay_sha256']==OVERLAY and proof['G_sha256']==b.G,'wrong M5')
    guard=keys.manifest()
    tickets,approved,locked=provenance(guard)
    policy=b.prospective(HOME,PIN)
    added=load_overlay(OVERLAY)
    m=json.loads(pinned(RELEASE/'release.json',release_sha).read_text())
    match=json.loads(pinned(MATCH/'match.json',m['match_sha256']).read_text())
    require(m['qa_sha256']==match['qa_sha256']==QA and m['boundary_sha256']==PIN and m['overlay_sha256']==OVERLAY
            and m['scale_index_sha256']==match['index_sha256']==proof['index_sha256'] and
            m['tickets_sha256']==json.loads(pinned(CHECKS/'qa.json',QA).read_text())['tickets_sha256'],'release inputs')
    with pinned(MATCH/'aliases.csv',match['aliases_sha256']).open() as f:
        aliases={r['parent'] for r in csv.DictReader(f)}
    admitted=[i for i,t in enumerate(tickets) if t['parent'] not in aliases]
    require(len(aliases)==match['aliases']==len(tickets)-len(admitted) and
            len(admitted)==m['frames']==m['trajectories']==m['parents']==m['source_rejoins']==m['readbacks'],'release coverage')
    def openfile(name,mode='r'):
        path=RELEASE/name
        require(path.resolve()==path,'release alias')
        return pinned(path,m['files'][name]['sha256']).open(mode)
    stats=Counter()
    by_source=defaultdict(Counter)
    unique=set()
    uids=set()
    signatures=set()
    trajectories=set()
    raw_keys=set()
    novel=set()
    forms=set()
    parser=Body()
    with openfile('index.csv') as index,openfile('lineage.csv') as lineage,openfile('dynamic.xyz','rb') as xyz:
        records=csv.DictReader(index)
        require(records.fieldnames==primary.FIELDS,'unsupported dynamic index')
        for i,(r,l) in enumerate(zip(records,csv.DictReader(lineage),strict=True)):
            require(r['frame']==l['frame']==str(i) and int(r['byte_offset'])==xyz.tell(),'span or ordinal')
            j=int(l['ticket'])
            require(i<len(admitted) and admitted[i]==j and r['file']=='dynamic.xyz','ticket ordinal')
            t=tickets[j]
            require(all(r[k]==t[k] for k in ('uid','key','raw_row_sha256','raw_mic_sha256','parent','family',
                     'reduced_formula','trajectory','step','source','edition')) and all(l[k]==t[k] for k in
                     ('relation','serialized_mic_sha256','scf')),'ticket/lineage mismatch')
            member,raw,printed=membership(r,t,approved,locked,policy,added)
            key=member,r['key']
            require(r['trajectory'] not in trajectories and r['parent'] not in unique and key not in raw_keys,
                    'duplicate parent, trajectory or key')
            unique.add(r['parent'])
            trajectories.add(r['trajectory'])
            raw_keys.add(key)
            actual=parser.verify(xyz.read(int(r['bytes'])),r,t)
            require(actual==printed,'serialized MIC mismatch')
            primary.unique(uids,signatures,r['uid'],raw,printed)
            if t['relation']=='novel':
                novel.add(r['parent'])
                forms.add(r['reduced_formula'])
            stats.update(frames=1,atoms=int(r['sites']),above64=int(int(r['sites'])>64),
                         low_sites=int(r['low_sites']),high_sites=int(r['high_sites']))
            stats[t['relation']]+=1
            by_source[r['source']][t['relation']]+=1
        require(not xyz.read(1) and stats['frames']==len(admitted)>0,'body length')
    disjoint(proof,novel,forms,raw_keys,uids,trajectories,signatures)
    out=dict(scope='Independent dynamic supplement only; not part of either primary scale arm',
             release_sha256=release_sha,primary_audit_sha256=proof_sha,primary_manifest_sha256=proof['manifest_sha256'],
             boundary_sha256=PIN,overlay_sha256=OVERLAY,inventory_sha256=INVENTORY,qa_sha256=QA,
             match_sha256=m['match_sha256'],aliases=len(aliases),trajectories=len(trajectories),
             novel_formulas=len(forms),by_source=by_source,**stats,
             code={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('scale_dynamic.cpp'),LIB)})
    with TemporaryDirectory(dir=HOME) as tmp:
        path=Path(tmp)/OUTPUT.name
        path.mkdir()
        (path/'audit.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
        path.rename(OUTPUT)
    print(dict(stats),'Independent dynamic proof',sha(OUTPUT/'audit.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('release_sha256')
    p.add_argument('primary_proof_sha256')
    args=p.parse_args()
    os.umask(0o077)
    require(not OUTPUT.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
            os.environ.get('OPENBLAS_NUM_THREADS')=='1','fresh CPU-only proof')
    audit(args.release_sha256,args.primary_proof_sha256)
