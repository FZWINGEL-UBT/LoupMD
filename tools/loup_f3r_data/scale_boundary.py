#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""OMat24 TRAIN density partition, not a novelty or holdout release.

Barroso-Luque et al. arXiv:2410.12771. Alexandria IDs: Cavignac et al.
doi:10.1088/2515-7639/ae6620; WBM-MatPES arXiv:2610.14891. Metadata only.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from freeze import PLAN, SPEC, million, require
import acquire
import joint_split
import release_slice
from prepare_growth import CensusReader, MEMBERS, TRAIN
from sources import LOCK, pinned

BASE = 'loup-f3r-scale-boundary-v1'
G = 'f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6'
INDEX = 'c9b65650e64e94e41b17c093a28dfc14f03add146ab199e5b75a3242c69b4430'
BENCHMARK = 'f72bec462833e1ce8ef7540cffe335b694afc0a67d640a4dc72aa684a8a07966'
PANEL = '8956d04f95c3b7e880981735a83cf96cd84bdd5e49566f4a86d5dac617ad582e'
GAP = 'c6f2ec8e4ee4997b48e99665747b2ace272a9ed4d29843cd970a6b377e7f0860'
SLICE = '483ce251b13478691007e408c182fc4dbc52688f6f1168daa90f64c25cda8f3a'
EXTRA = {'loup-f-refine/candidates61/pool.csv':acquire.PAST['loup-f-refine/candidates61b/pool.csv'],
         'loup-f2-data/pressure-wbm/dev2/frames.csv':'7b05277d8091dc3cf6f2ab9916f508029f907952f9479f4ddbbecf6725ce03d7',
         'loup-f3r-e24-gap/matched/pairs.csv':GAP}
COLUMNS = 'parent,reduced_formula,sites,stem,tag'


def history_module():
    # The producer's boundary.py imports census.py with a directory-relative
    # members.json. Only the producer needs these imports, not consumers.
    sys.path.insert(0,str(million.RECIPE))
    import holdout_history
    return holdout_history


def sha(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        while data:=f.read(1<<20):
            h.update(data)
        return h.hexdigest()


def shape(form):
    return tuple(sorted(map(int,re.findall('[0-9]+',form))))


def consistent(form,stem):
    pattern = stem.partition('_')[0]
    if not re.fullmatch('(?:[A-Z][0-9]*)+',pattern):
        return False
    from math import gcd
    n = [int(x or 1) for x in re.findall('[A-Z]([0-9]*)',pattern)]
    divisor = gcd(*n)
    return tuple(sorted(v//divisor for v in n))==shape(form)


def identity(uid,parent,form,n,stem,tag):
    m = acquire.TAG.match(uid)
    return bool(m and tag==m[1] and uid.startswith(parent+'_') and 2<=n<=120 and
                re.fullmatch(r'agm\d+',parent) and consistent(form,stem))


def load(root,digest):
    folder = Path(root)/BASE
    meta = json.loads(pinned(folder/'boundary.json',digest).read_text())
    require(meta['G_sha256']==G and meta['script_sha256']==sha(Path(__file__)),'different boundary protocol')
    with pinned(folder/'parents.csv',meta['parents_sha256']).open() as f:
        r = csv.reader(f)
        require(next(r)==COLUMNS.split(','),'parent schema')
        parents = {p:(form,int(n),stem,tag) for p,form,n,stem,tag in r}
    require(len(parents)==meta['active'],'allow-list population')
    return parents


class Prospective:
    """Identity only. Caller verifies member, key, geometry and trajectory uniqueness."""
    def __init__(self,root,digest):
        self.allow = load(root,digest)
        folder = Path(root)/BASE
        manifest = json.loads(pinned(folder/'boundary.json',digest).read_text())
        data = json.loads(pinned(folder/'hard.json',manifest['hard_sha256']).read_text())
        self.hard = {k:set(map(tuple,v)) if k.endswith('shapes') else set(v) for k,v in data.items()}
        self.g_forms = self.hard['g_forms']
        self.g_parents = self.hard['g_parents']
        self.blocked_stems = self.hard['protected_stems']-self.hard['g_stems']
        self.blocked_tags = self.hard['protected_tags']-self.hard['g_tags']

    def reason(self,uid,parent,form,n,stem,tag,trajectory):
        h = self.hard
        if not trajectory or not identity(uid,parent,form,n,stem,tag):
            return 'deny/lineage'
        if parent in h['parents'] or uid in h['uids'] or trajectory in h['trajectories']:
            return 'deny/identity'
        if form in h['forms'] or stem in h['stems']:
            return 'deny/formula_or_lock'
        if parent in self.g_parents:
            return 'repeat' if self.allow.get(parent)==(form,n,stem,tag) else 'deny/other_G'
        if form in self.g_forms:
            return 'deny/known_formula'
        if stem in self.blocked_stems or tag in self.blocked_tags:
            return 'deny/new_prototype_overlap'
        if shape(form) in h['unknown_shapes'] and shape(form) not in h['g_shapes']:
            return 'deny/new_shape_overlap'
        return 'novel'


def prospective(root,sha):
    return Prospective(root,sha)


class Inventory:
    def __init__(self,root,history):
        self.root,self.history = root,history
        self.inputs,self.counts = {},Counter()
        self.h = defaultdict(set)
        self.locked = defaultdict(list)
        self.replay = set()
        self.quiet = set()

    def file(self,name,pin):
        require(self.inputs.setdefault(name,pin)==pin,'conflicting pin')
        return pinned(self.root/name,pin)

    def rows(self,name,pin):
        with self.file(name,pin).open(newline='') as f:
            yield from csv.DictReader(f)

    def add(self,source,uid,parent,form,stem='',tag='',trajectory='',mic=''):
        require(form and shape(form),source)
        self.counts[source]+=1
        h = self.h
        for key,value in (('uids',uid),('parents',parent),('forms',form),('trajectories',trajectory),('mic',mic)):
            if value:
                h[key].add(value)
        m = acquire.TAG.match(uid)
        if tag or m:
            h['protected_tags'].add(tag or m[1])
        stem = stem.partition(':')[0]
        if stem and self.history.stem_shape(stem)==shape(form):
            h['protected_stems'].add(stem)
        else:
            h['unknown_shapes'].add(shape(form))

    def exclusions(self):
        h = self.h
        lock = json.loads(self.file(LOCK,PLAN['exclusion_only'][LOCK]).read_text())
        for name,pin in (acquire.PAST|EXTRA).items():
            for r in self.rows(name,pin):
                form = r.get('reduced_formula') or r['formula']
                self.add(name,r.get('uid',''),r['parent'],form,r.get('prototype_stem') or r.get('family',''),
                         r.get('tag') or r.get('prototype',''),r.get('trajectory',''),r.get('raw_mic_sha256',''))
                if 'replay_uid' in r:
                    self.replay.add(r['replay_uid'])
                if name.endswith('records.csv'):
                    require(self.history.stem_shape(r['prototype_stem'])==shape(form),'unresolved locked prototype')
                    if r['tier']!='seen':
                        h['stems'].add(r['prototype_stem'])
                    self.locked[r['member']].append(int(r['key']))
                elif name.endswith('/certified.csv'):
                    h['certified_shapes'].add(shape(form))
        require(len(h['stems'])==254 and self.counts[PLAN['purge']+'/bp100/certified.csv']==28 and
                sum(map(len,self.locked.values()))==2100,'locked census')
        lines = self.file('loup-f3r-alex25-meta1/ids.csv',BENCHMARK).read_text().splitlines()
        h['benchmark_ids'].update(lines[1:])
        require(lines[0]=='# mat_id' and len(h['benchmark_ids'])==214722,'benchmark IDs')
        h['parents'].update(h['benchmark_ids'])
        for r in self.rows('loup-f-refine/quiet51/index.csv','25059606cb8dea42dc21aa2b3b70661a544d88f42719ab165309c7cfb1cc84b7'):
            self.quiet.add(int(r['matpes_offset']))
        # Only the TRAIN probe members, never quarantined or screened-only
        # archives. Parse the upstream metadata allow-list, not label fields.
        db = acquire.lock
        import census
        db.census=census
        for member,pin in lock['probe_members'].items():
            require(member not in lock['quarantined_members'] and member not in self.locked,'unsafe probe')
            with db.database(self.file('loup-f2-data/probe/'+member,pin)) as env,env.begin() as txn:
                for key,raw in txn.cursor():
                    if key.isdigit():
                        blob=zlib.decompress(raw)
                        uid=db.field(blob,'sid')
                        form=self.history.boundary.formula(bytes(sorted(db.array(blob,'numbers'))))
                        label=db.META['parent_prototype_label'].search(blob)
                        self.add('probe',uid,uid.partition('_')[0],form,label[1].decode() if label else '')
        return lock

    def historical(self):
        b = self.history.boundary
        stems = {}
        for group,pin in self.history.PROTOTYPES.items():
            for r in self.rows(f'loup-f-{group}/panel/prototypes.csv',pin):
                if r['prototype_stem']:
                    stems[r['uid']]=r['prototype_stem']
        with self.file('loup-f-million/data/tmp/boundary.pkl',PANEL).open('rb') as f:
            _,hold,_,_=CensusReader(f).load()
        require(set(hold)=={(k,h) for k in b.evals for h in b.heads},'development index')
        for (split,head),rows in hold.items():
            for uid,parent,form,_ in rows:
                self.add('panel/'+split+'/'+head,uid,parent,form,stems.get(uid,''))
        manifest=json.loads(million.load('million_sources.json',million.SOURCE_SHA256))
        covered={manifest['inputs'][str(p.relative_to(self.root))] for paths in b.evals.values() for p in paths}
        text=self.file('loup-f-long120/panel/pool.json',self.history.INVENTORY).read_text()
        inputs,_=json.JSONDecoder().raw_decode(text,re.search(r'"inputs":\s*',text).end())
        files={v['sha256']:k for k,v in inputs.items() if k.endswith('.xyz')}
        require(len(files)==164 and TRAIN.issubset(files.values()),'prior split inventory')
        # Historical local diagnostic copies only. Never follow an upstream
        # archive or open official validation/test sets. Ignore label columns.
        for pin,name in files.items():
            if pin in covered or name in TRAIN or name.endswith('/data/append.xyz'):
                continue
            for _,header,atoms in b.frames(self.file(name,pin)):
                ids={k:v.decode() for k,v in re.findall(rb'\b(sid|mp_id|matpes_id)=([^ \n]+)',header)}
                uid=ids.get(b'sid') or ids.get(b'matpes_id','')
                parent=ids.get(b'mp_id') or uid.partition('_')[0]
                form=self.history.boundary.formula(bytes(sorted(b.Z[a.split(None,1)[0].decode()] for a in atoms)))
                self.add('archived_local',uid,parent,form,stems.get(uid,''))
        start=json.loads(pinned(SPEC.with_name('screen_start32.json'),release_slice.START).read_text())
        for base,pins in [('',PLAN['smoke_only']),('loup-f3r-screen/start32/split/',start['inputs']),
                          ('loup-f3r-curve/split/',joint_split.CURVE),('loup-f3r-gym/transfer01/',joint_split.TRANSFER)]:
            for name,pin in pins.items():
                for raw in joint_split.blocks(self.file(base+name,pin)):
                    self.add('train_as_probe',*joint_split.identity(raw))
        split=json.loads(self.file('loup-f3r-mature/slice1/split.json',SLICE).read_text())
        for head,rows in split['train'].items():
            for row in rows:
                self.add('mature_projection',row['uid'],row['parent'],row['reduced_formula'])
        # PhononDB, MD, molecular and close-contact controls from the signed
        # growth and source protocols, including earlier transfer identities.
        self.h['parents'].update(('mp-149','mp-5229','mp-639741','mp-1093742','mp-23339','mp-27852','mp-976181'))
        for form in ('Si1','O2Si1','O3Sr1Ti1','O1Si3','Ag2Ba2In1','Cd1Se3','As1Cl6Na3','Dy2Pm1Y7',
                     'Cl6Gd1Na1Rb2','Cu1Fe1Hf2','Br1Na1O3','Cl2Hg3Te2','B1H4Na1','O1Sr1'):
            self.add('physics','','',form)

    def active(self,g):
        h=self.h
        candidates={}
        removed={(r['block'],r['frame']):r for r in g['removed']}
        hashes={k:hashlib.sha256() for k in g['trace']}
        old='loup-f3r-integrity/v1/frames.csv'
        with self.file(old,INDEX).open(newline='') as f:
            rows=csv.reader(f)
            head=next(rows)
            require(head[7:10]==['uid','parent','reduced_formula'] and head[20]=='sites','frame index')
            for r in rows:
                block,frame,source=r[:3]
                uid,parent,form=r[7:10]
                if block=='bp100':
                    if uid in self.replay or int(r[18]) in self.quiet:
                        self.replay.discard(uid)
                        self.quiet.discard(int(r[18]))
                        self.add('pressure_controls',uid,parent,form)
                    if (block,int(frame)) in removed:
                        rec=removed.pop((block,int(frame)))
                        require(rec['uid']==uid and rec['sha256']==r[17],'guarded removal')
                        self.add('G_removed',uid,parent,form)
                        continue
                hashes[source].update(f'{uid},{parent}\n'.encode())
                h['g_parents'].add(parent)
                h['g_forms'].add(form)
                h['g_shapes'].add(shape(form))
                if parent in h['parents'] or uid in h['uids']:
                    h['forms'].add(form)
                if source!='omat24':
                    require(shape(form) not in h['certified_shapes'],'conditional purge broken')
                    continue
                stem=sys.intern(r[13])
                tag=acquire.TAG.match(uid)
                tag=sys.intern(tag[1]) if tag else ''
                n=int(float(r[20]))
                require(stem not in h['stems'],'locked stem in active G')
                h['g_stems'].add(stem)
                if tag:
                    h['g_tags'].add(tag)
                if block=='random':
                    h['g_dynamic'].add(parent)
                    continue
                val=(form,n,stem,tag)
                if candidates.setdefault(parent,val)!=val or not identity(uid,parent,form,n,stem,tag):
                    candidates[parent]=None
        require(not self.quiet and not self.replay and not removed and all(hashes[k].hexdigest()==v['uid_parent']
                for k,v in g['trace'].items()),'G or pressure replay mismatch')
        require(len(candidates)==1633007,'wrong static parent universe')
        return candidates


def dump(path,obj):
    with path.open('x') as out:
        json.dump(obj,out,sort_keys=True,allow_nan=False)
        out.write('\n')
    return sha(path)


def freeze(root,out):
    path=root/'loup-f-million/data'
    os.environ.update(LOUPF_DATA_ROOT=str(root),LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    os.chdir(path)
    inventory=Inventory(root,history_module())
    g=json.loads(inventory.file('loup-f3r-curated-v1/curation.json',G).read_text())
    lock=inventory.exclusions()
    inventory.historical()
    print('Hard identities',len(inventory.h['parents']),len(inventory.h['forms']),flush=True)
    parents=inventory.active(g)
    h=inventory.h
    counts=Counter()
    with (out/'parents.csv').open('x') as f:
        f.write(COLUMNS+'\n')
        for p,row in parents.items():
            if not row:
                counts['lineage']+=1
            elif p in h['parents']:
                counts['hard_parent']+=1
            elif p in h['g_dynamic']:
                counts['trajectory_parent']+=1
            elif row[0] in h['forms']:
                counts['hard_formula']+=1
            else:
                form,n,stem,tag=row
                f.write(f'{p},{form},{n},{stem},{tag}\n')
                counts['authorized']+=1
    print('Parent waterfall',counts,flush=True)
    banned=lock['quarantined_members']|lock['probe_members']
    members=json.loads(inventory.file('loup-f-million/data/members.json',MEMBERS).read_text())
    require(len(members)==1408 and all(v['split']=='train' and '/241018/omat/train/' in v['url'] for v in members.values()) and
            not {v['member'] for v in members.values()}.intersection(banned) and
            not {v['sha256'] for v in members.values()}.intersection(banned.values()),'source quarantine')
    receipt=dict(protocol='F3R-scale-density-v1',G_sha256=G,script_sha256=sha(Path(__file__)),
                 active=counts['authorized'],waterfall=counts,inputs=inventory.inputs,rows=inventory.counts,
                 parents_sha256=sha(out/'parents.csv'),hard_counts={k:len(v) for k,v in h.items()},
                 hard_sha256=dump(out/'hard.json',{k:sorted(v) for k,v in h.items()}),
                 banned_members=banned,screened_members=lock['screened_strict_only']['members'],locked_keys=inventory.locked)
    filename=out/'boundary.json'
    filename.write_text(json.dumps(receipt,sort_keys=True,indent=2)+'\n')
    digest=sha(filename)
    (out/'boundary.sha256').write_text(digest+'  boundary.json\n')
    return digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    dest=p.parse_args().out.resolve()
    root=Path('/mnt/homes/zwingel')
    require(dest.parent==root and dest.name.startswith(BASE) and not dest.exists() and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('OPENBLAS_NUM_THREADS')=='1','fresh CPU output')
    with TemporaryDirectory(dir=root/'loup-f3r-integrity') as tmp:
        out=Path(tmp)/'release'
        out.mkdir()
        digest=freeze(root,out)
        for f in out.iterdir():
            f.chmod(0o400)
        out.rename(dest)
        dest.chmod(0o500)
        print(digest,flush=True)


if __name__=='__main__':
    main()
