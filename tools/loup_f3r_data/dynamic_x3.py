#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""X3: replace only the last N ordered add3 slots with N admitted dynamics.

No training, resampling, optimization, or changes to M3/M5. OMat24:
Barroso-Luque et al. https://arxiv.org/abs/2410.12771 (CC BY 4.0).
"""

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scale_base import HOME, RELEASE, FIELDS, G_PIN, ADD3, ORDINARY, MP, PROTECTED, info, digest, pinned, require, save
from dynamic_release import DEST as DYNAMIC, PRIMARY, LINEAGE

DEST = HOME/'loup-f3r-x3-v1'
PRIMARY_PROOF = 'e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a'
EXTRA = 'a5d608eead0ff1c10373c15b688551283455a0bcde1a43fede22fd1e7aa61912'
EXTRA_PROOF = 'fbbf8a2958bc1b6f972daa955ff5d8c503cb6a75abbef86e146fe269478767b1'
NATIVE = 'f08a4fc4c426f8ff0cb837422af091ba2821b0985318fc45eabbfabdf8164fe2'
HEADER = ['head','start','frames','file','source','source_frame','bytes','sha256']


def inputs():
    p = json.loads(pinned(RELEASE/'manifest.json',PRIMARY).read_text())
    d = json.loads(pinned(DYNAMIC/'release.json',EXTRA).read_text())
    guard = json.loads(pinned(HOME/'loup-f3r-scale-audit-v1/audit.json',PRIMARY_PROOF).read_text())
    extra = json.loads(pinned(HOME/'loup-f3r-dynamics-audit-v1/audit.json',EXTRA_PROOF).read_text())
    native = json.loads(pinned(HOME/'loup-f3r-dynamics-native-v1/native.json',NATIVE).read_text())
    require(guard['manifest_sha256']==d['primary_manifest_sha256']==extra['primary_manifest_sha256']==PRIMARY
            and guard['G_sha256']==p['G_sha256']==G_PIN and extra['primary_audit_sha256']==PRIMARY_PROOF
            and extra['release_sha256']==native['release']==EXTRA, 'unapproved releases')
    for key in ('boundary_sha256','overlay_sha256'):
        require(p[key]==guard[key]==d[key]==extra[key], 'mismatched vetoes')
    require(0 < d['frames']==extra['frames']==native['labelled_efs_frames']==extra['trajectories'] < ADD3
            and not extra['aliases'] and native['head_id']==1 and not native['add_to_vocab'], 'unverified dynamic body')
    return p,d


def mass(r):
    n, low, high = map(int,(r[7],r[21],r[22]))
    return dict(frames=1, atoms=n, low_sites=low, high_sites=high, quiet_frames=int(2*low >= n),
                nonunit_weight=int(float(r[12]) != 1), above64=int(n>64))


def exposure(p,d):
    """Count histories in the two 3M pools before any training draws."""
    keep = ADD3 - d['frames']
    old, additions = Counter(), set()
    prior_trajectories, removed = set(), set()
    stats = defaultdict(Counter)
    sources, histories = Counter(), Counter()
    prefix_bytes = 0
    with pinned(RELEASE/'index.csv',p['files']['index.csv']['sha256']).open() as f:
        rows = csv.reader(f)
        require(next(rows)==FIELDS, 'primary index schema')
        for r in rows:
            file, parent = r[24], r[4]
            if file == 'add5.xyz':
                continue
            if file == 'add3.xyz':
                slot = len(additions)
                require(int(r[0])==ORDINARY+slot and parent not in additions, 'add3 order or repeated parent')
                additions.add(parent)
                if slot < keep:
                    require(int(r[19])==prefix_bytes, 'non-contiguous prefix')
                    prefix_bytes += int(r[20])
                    stats['retained'].update(mass(r))
                else:
                    removed.add(parent)
                    sources[r[17]] += 1
                    stats['outgoing'].update(mass(r))
            else:
                require(file in ('ordinary.xyz','protected.xyz'), 'unexpected source block')
                old[parent] += 1
                if r[16]:
                    prior_trajectories.add(r[15])
    require(len(additions)==ADD3 and len(removed)==d['frames'] and additions<=old.keys()
            and sum(old.values())==ORDINARY+PROTECTED and len(prior_trajectories)==65536, 'G support')
    dose = Counter(old.values())
    for parent in additions:
        dose[old[parent]] -= 1
        dose[old[parent]+1] += 1
    require({str(k):v for k,v in dose.items() if v}==p['tiers']['3M']['omat_parent_doses'], 'M3 dose mismatch')
    m3 = dict(dose)
    for parent in removed:
        dose[old[parent]+1] -= 1
        dose[old[parent]] += 1
    novel_forms, incoming, trajectories = set(), set(), set()
    with pinned(DYNAMIC/'index.csv',d['files']['index.csv']['sha256']).open() as ds, \
         pinned(DYNAMIC/'lineage.csv',d['files']['lineage.csv']['sha256']).open() as ls:
        rows, meta = csv.reader(ds), csv.reader(ls)
        require(next(rows)==FIELDS and next(meta)==LINEAGE.split(','), 'dynamic schema')
        for i,(r,a) in enumerate(zip(rows,meta,strict=True)):
            parent = r[4]
            require(int(r[0])==i and r[0]==a[0] and parent not in incoming and r[15] not in prior_trajectories,
                    'dynamic order or identity')
            incoming.add(parent)
            trajectories.add(r[15])
            stats['incoming'].update(mass(r))
            if parent not in old:
                require(a[2]=='novel','missing G history')
                histories['novel'] += 1
                novel_forms.add(r[5])
                dose[1] += 1
            else:
                require(a[2]=='repeat','unapproved historical parent')
                key = 'repeat_replacing_same_parent_in_set' if parent in removed else (
                    'repeat_with_retained_add3' if parent in additions else 'repeat_G_only')
                histories[key] += 1
                count = old[parent] + int(parent in additions and parent not in removed)
                dose[count] -= 1
                dose[count+1] += 1
    require(len(trajectories)==len(incoming)==d['frames'] and len(novel_forms)==d['groups']['novel']['formulas']
            and min(dose.values())>=0 and sum(k*v for k,v in dose.items())==ORDINARY+ADD3+PROTECTED, 'X3 coverage')
    change = {k:v-stats['outgoing'][k] for k,v in stats['incoming'].items()}
    baseline = {k:p['tiers']['3M'][k] for k in ('frames','atoms','low_sites','high_sites')}
    x3 = {k:v+change[k] for k,v in baseline.items()}
    ordinary = ORDINARY+ADD3
    visits = 24*438439/ordinary
    expected = dict(epochs=24, ordinary_pool=ordinary, draws_per_epoch=438439, visits_per_ordinary_row=visits,
                    new_presentations=visits*d['frames'], unique_new=d['frames']*(1-(1-438439/ordinary)**24),
                    protected_dynamic_presentations=24*len(prior_trajectories),
                    delta={k:v*visits for k,v in change.items()})
    return prefix_bytes, dict(m3=baseline,x3=x3,delta=change,blocks=stats,incoming_histories=histories,
                              outgoing_sources=sources,m3_omat_parent_doses=m3,x3_omat_parent_doses=dict(+dose),
                              m3_omat_parents=len(old),x3_omat_parents=sum(dose.values()),new_formulas=len(novel_forms),
                              m3_trajectories=len(prior_trajectories),x3_trajectories=len(prior_trajectories)+len(trajectories),
                              expected_e24=expected)


def copy_prefix(path, target, n, expected):
    whole, prefix = hashlib.sha256(), hashlib.sha256()
    with path.open('rb') as src, target.open('xb') as out:
        while data := src.read(4<<20):
            whole.update(data)
            if n:
                part = memoryview(data)[:n]
                prefix.update(part)
                out.write(part)
                n -= len(part)
    require(not n and whole.hexdigest()==expected and digest(target)==prefix.hexdigest(), 'prefix byte proof')
    target.chmod(0o400)
    return prefix.hexdigest()


def build(stage,p,d):
    prefix_bytes, coverage = exposure(p,d)
    files = {}
    starts = Counter()
    specs = [('matpes',MP,'matpes.xyz','matpes.xyz'),('omat24',ORDINARY,'ordinary.xyz','ordinary.xyz'),
             ('omat24',ADD3-d['frames'],'add3_prefix.xyz','add3.xyz'),('omat24',d['frames'],'dynamic.xyz','dynamic.xyz'),
             ('omat24',PROTECTED,'protected.xyz','protected.xyz')]
    with (stage/'index.csv').open('x',newline='') as f:
        index = csv.writer(f,lineterminator='\n')
        index.writerow(HEADER)
        for head,count,name,src in specs:
            root, manifest = (DYNAMIC,d) if name=='dynamic.xyz' else (RELEASE,p)
            source, target = root/src, stage/name
            source_pin = manifest['files'][src]
            if src=='add3.xyz':
                sha = copy_prefix(source,target,prefix_bytes,source_pin['sha256'])
            else:
                require(source_pin['frames']==count, 'incorrect source count')
                target.symlink_to(pinned(source,source_pin['sha256']))
                sha = source_pin['sha256']
            files[name] = dict(frames=count,bytes=target.stat().st_size,sha256=sha)
            index.writerow([head,starts[head],count,name,source.relative_to(HOME),0,files[name]['bytes'],sha])
            starts[head] += count
    require(starts==dict(matpes=MP,omat24=ORDINARY+ADD3+PROTECTED), 'changed head sizes')
    files['index.csv'] = info(stage/'index.csv', len(specs))
    save(stage/'manifest.json',dict(scope='X3 optional fixed-frame companion, not part of M3/M5. No training authorized.',
         protocol='X3-v1',source_license=d['license'],script_sha256=digest(Path(__file__)),files=files,
         frames=sum(starts.values()),head_frames=starts,omat_order=[x[2] for x in specs[1:]],substitutions=d['frames'],
         G_sha256=G_PIN,primary_manifest_sha256=PRIMARY,primary_audit_sha256=PRIMARY_PROOF,dynamic_release_sha256=EXTRA,
         dynamic_audit_sha256=EXTRA_PROOF,dynamic_native_sha256=NATIVE,boundary_sha256=p['boundary_sha256'],
         overlay_sha256=p['overlay_sha256'],coverage=coverage))
    for name in ('index.csv','manifest.json'):
        (stage/name).chmod(0o400)


if __name__ == '__main__':
    os.umask(0o077)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not DEST.exists(), 'need CPU and a fresh destination')
    p,d = inputs()
    with TemporaryDirectory(dir=HOME,prefix='.loup-f3r-x3-') as tmp:
        stage = Path(tmp)
        stage.chmod(0o700)
        build(stage,p,d)
        stage.rename(DEST)
        DEST.chmod(0o500)
    print(digest(DEST/'manifest.json'), 'manifest.json',flush=True)
