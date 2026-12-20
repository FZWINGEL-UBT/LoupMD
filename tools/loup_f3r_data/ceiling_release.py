#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Publish the committed nested T selection, including its fixed internal monitor.

OMat24 TRAIN, Barroso-Luque et al. https://arxiv.org/abs/2410.12771 (CC BY 4.0).
No raw archives, other splits, previous models or predictions are read.
"""

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.data import atomic_numbers, chemical_symbols

import ceiling as plan
import dynamic_release as contacts
from scale_base import HOME, RELEASE, FIELDS, MEMBERS, MEMBER_PIN, MP, ADD3, ORDINARY, info, digest, pinned, require, save

PIN = '0b57740186124917107d93074e554f6f29e0d28a7baf528c2d655cd237e94ce7'
COLUMNS = FIELDS + 't_ordinal omat_ordinal source_file source_offset stem tag stratum shell rare_endpoints'.split()


def load_ledger(freeze):
    with pinned(plan.FREEZE/'selection.csv',freeze['selection_sha256']).open(newline='') as f:
        wanted = {int(r['omat_ordinal']):(int(r['shell']),r['stratum']) for r in csv.DictReader(f)}
    require(len(wanted)==plan.TIERS[-1]+plan.EVAL, 'selection size')
    rows = {}
    with (RELEASE/'index.csv').open('rb') as f:
        header = next(f)
        require(header.decode().strip().split(',')==FIELDS, 'ledger schema')
        h = hashlib.sha256(header)
        for i,line in enumerate(f):
            h.update(line)
            if i not in wanted:
                continue
            r = dict(zip(FIELDS,line.decode().strip().split(','),strict=True))
            shell,stratum = wanted[i]
            require(ORDINARY<=i<plan.END and i==int(r['frame']) and r['file']==('add3.xyz' if i<ORDINARY+ADD3 else 'add5.xyz')
                    and r['weight']=='1' and float(r['peak_eVA'])<=35 and r['edition']=='241018' and r['trajectory']==r['uid']
                    and not r['step'] and r['uid'].startswith(r['parent']+'_'), 'wrong T origin')
            r.update(omat_ordinal=i,t_ordinal=i+MP,source_file=r['file'],source_offset=int(r['byte_offset']),
                     shell=shell,stratum=stratum,stem=r['family'].partition(':')[0],tag=plan.TAG.match(r['uid'])[1])
            nominee = plan.Nominee(b'',i,r['stem'],r['tag'],plan.SOURCES[r['source']],int(r['sites']),float(r['peak_eVA']),True)
            require(plan.group(plan.ELEMENT.findall(r['reduced_formula']),nominee)==stratum, 'stratum drift')
            rows[i] = r
        require(h.hexdigest()==freeze['sources']['index_sha256'] and len(rows)==len(wanted), 'M5 ledger changed')
    for key in ('parent','uid','trajectory','reduced_formula','raw_mic_sha256','frame_sha256','raw_row_sha256'):
        require(len({r[key] for r in rows.values()})==len(rows), ('collision',key))
    require(len({(r['shard'],r['key']) for r in rows.values()})==len(rows), 'duplicate raw key')
    return [rows[i] for i in wanted]


def guard(rows, pins):
    base, overlay = HOME/'loup-f3r-scale-boundary-v1', HOME/'loup-f3r-scale-overlay-v1'
    manifest = json.loads(pinned(base/'boundary.json',pins['boundary_sha256']).read_text())
    extra = json.loads(pinned(overlay/'manifest.json',pins['overlay_sha256']).read_text())
    require(extra['boundary_sha256']==pins['boundary_sha256'], 'boundary/overlay mix')
    denied = set(pinned(overlay/'forms.txt',extra['forms_sha256']).read_text().splitlines())
    require(denied.isdisjoint(r['reduced_formula'] for r in rows), 'public formula veto')
    members = json.loads(pinned(MEMBERS,MEMBER_PIN).read_text())
    banned = manifest['banned_members']
    banned_hashes = set(banned.values())
    expect = {}
    for r in rows:
        path = Path(r['shard'])
        m = members[path.name]
        # ASE row keys are one-based; M5 ordinals and byte offsets are not.
        require(path.parent==Path('loup-f-balance/data/raw') and m['split']=='train' and '/241018/omat/train/' in m['url']
                and m['calc_id']==r['source'] and m['member'] not in banned and m['sha256'] not in banned_hashes
                and 1<=int(r['key'])<=m['rows'], 'member origin')
        expect[r['parent']] = [r[k] for k in ('reduced_formula','sites','stem','tag')]
    with pinned(base/'parents.csv',manifest['parents_sha256']).open() as f:
        require(next(f).strip()=='parent,reduced_formula,sites,stem,tag','wrong allow-list')
        for line in f:
            parent,_,fields = line.rstrip().partition(',')
            if parent in expect:
                require(expect.pop(parent)==fields.split(','), 'not the signed parent tuple')
    require(not expect, 'parent not authorized')
    hard = json.loads(pinned(base/'hard.json',manifest['hard_sha256']).read_text())
    for field,key in (('parent','parents'),('parent','benchmark_ids'),('trajectory','trajectories'),('uid','uids'),
                      ('reduced_formula','forms'),('raw_mic_sha256','mic'),('stem','stems')):
        require(set(hard[key]).isdisjoint(r[field] for r in rows), ('hard veto',key))
    return dict(member_sha256=MEMBER_PIN,parents_sha256=manifest['parents_sha256'],hard_sha256=manifest['hard_sha256'],
                overlay_forms_sha256=extra['forms_sha256'],unrecovered_ids=extra['unrecovered_ids'])


def extract(rows):
    # The source release binds every frame hash. Seek only approved TRAIN
    # byte spans, in ascending source order rather than shuffled tier order.
    data = {}
    with ExitStack() as stack:
        files = {k:stack.enter_context((RELEASE/k).open('rb')) for k in ('add3.xyz','add5.xyz')}
        for r in sorted(rows,key=lambda x:x['omat_ordinal']):
            src = files[r['source_file']]
            src.seek(r['source_offset'])
            block = src.read(int(r['bytes']))
            require(hashlib.sha256(block).hexdigest()==r['frame_sha256'], 'source payload drift')
            data[r['uid']] = block
    return data


def check_payloads(rows, data, geometry, boundary):
    signatures = set()
    numbers = {}
    for r in rows:
        n,h,*body = data[r['uid']].splitlines()
        require(boundary.identity(h)==(r['uid'],r['parent']) and int(n)==int(r['sites'])==len(body)
                and b'weight=1' in h.split(), 'wrong TRAIN label identity')
        z,cell,pos,f,energy,stress = geometry.decode((n,h,body))
        require(boundary.formula(bytes(sorted(z)))==r['reduced_formula'], 'chemistry mismatch')
        numbers[r['uid']] = z
        pos = np.ascontiguousarray(pos)
        keys,dmin,_,vpa,recip,_ = geometry.geometry(z,cell,pos)
        require(keys[0].hex()==r['raw_mic_sha256'] and signatures.isdisjoint(keys) and dmin>=.75 and
                3<=vpa<=120 and recip<=1, 'periodic mismatch or collision')
        signatures.update(keys)
        mag = np.linalg.norm(f,axis=1)
        require(-30<=energy/len(z)<=5 and np.abs(stress).max()<=2 and len(stress)==9
                and np.array_equal(stress.reshape(3,3),stress.reshape(3,3).T) and np.linalg.norm(f.mean(axis=0))<=.001
                and abs(mag.max()-float(r['peak_eVA']))<1e-13 and (mag<.5).sum()==int(r['low_sites'])
                and (mag>=5).sum()==int(r['high_sites']), 'TRAIN label audit')
        r['rare_endpoints'] = contacts.endpoints(z,cell,pos,f)
        require(0<=r['rare_endpoints']<=int(r['high_sites']), 'rare endpoints')
    return numbers


def populations(rows):
    train, monitor = rows[:plan.TIERS[-1]], rows[plan.TIERS[-1]:]
    require(len(monitor)==plan.EVAL and all(not r['shell'] for r in monitor), 'monitor size/order')
    for key in ('stem','tag','parent','reduced_formula','uid','trajectory','raw_mic_sha256'):
        require({r[key] for r in train}.isdisjoint(r[key] for r in monitor), ('fit/monitor overlap',key))
    for n in plan.TIERS:
        require(train[:n]==[r for r in train if 0<r['shell']<=n], 'not nested')
        yield f'fit-{n}',train[:n]
    yield 'eval',monitor


def summarize(rows, numbers, vocab, quotas):
    counts = Counter(r['stratum'] for r in rows)
    require(counts=={k:v*len(rows)//plan.TIERS[0] for k,v in quotas.items()}, 'unmatched strata')
    z = [numbers[r['uid']] for r in rows]
    element_sites = Counter(i for cell in z for i in cell)
    require(set(element_sites)<=vocab and (not rows[0]['shell'] or set(element_sites)==vocab), 'unknown species')
    matrix = np.array([np.bincount(list(cell),minlength=100) for cell in z],dtype=float)[:,sorted(vocab)]
    # Report composition design support, not an E0 fit. The monitor never
    # contributes to vocab, E0, descriptor ranges or any fitted statistic.
    rank = int(np.linalg.matrix_rank(matrix))
    if rows[0]['shell']:
        require(rank==len(vocab), 'rank-deficient elemental reference design')
    return dict(frames=len(rows),sites=sum(element_sites.values()),low_sites=sum(int(r['low_sites']) for r in rows),
                high_sites=sum(int(r['high_sites']) for r in rows),rare_endpoints=sum(r['rare_endpoints'] for r in rows),
                element_sites={chemical_symbols[k]:v for k,v in element_sites.items()},composition_rank=rank,
                source=Counter(r['source'] for r in rows),blocks=Counter(r['source_file'] for r in rows),
                shells=Counter(r['shell'] for r in rows),stems=len({r['stem'] for r in rows}),tags=len({r['tag'] for r in rows}),
                strata_sha256=hashlib.sha256(json.dumps(counts,sort_keys=True).encode()).hexdigest(),
                uid_sha256=hashlib.sha256(''.join(r['uid']+'\n' for r in rows).encode()).hexdigest())


def publish(stage, label, rows, data, sites):
    xyz, table = stage/f'{label}.xyz', stage/f'{label}.csv'
    with xyz.open('xb') as f, table.open('x',newline='') as ledger:
        writer = csv.DictWriter(ledger,COLUMNS,lineterminator='\n')
        writer.writeheader()
        for i,r in enumerate(rows):
            writer.writerow(dict(r,file=xyz.name,byte_offset=f.tell(),frame=i))
            f.write(data[r['uid']])
    with xyz.open('rb') as f, table.open(newline='') as ledger:
        for i,(r,item) in enumerate(zip(rows,csv.DictReader(ledger),strict=True)):
            ref = dict(r,file=xyz.name,byte_offset=f.tell(),frame=i)
            require(item=={k:str(v) for k,v in ref.items()} and f.read(int(r['bytes']))==data[r['uid']], 'XYZ readback')
        require(not f.read(1), 'unindexed XYZ tail')
    return {p.name:dict(info(p,len(rows)),sites=sites) for p in (xyz,table)}


def main():
    os.umask(0o077)
    work = Path.cwd()
    require(work.parent==HOME and os.environ.get('TMPDIR')==str(work) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
            and not plan.ROOT.exists() and __debug__, 'fresh NFS CPU-only execution required')
    freeze = json.loads(pinned(plan.FREEZE/'freeze.json',PIN).read_text())
    require(freeze['script_sha256']==digest(Path(plan.__file__)) and freeze['sources']==plan.provenance(), 'wrong freeze')
    rows = load_ledger(freeze)
    lineage = guard(rows,freeze['sources'])
    print('T boundary verified',len(rows),flush=True)
    data = extract(rows)
    print('T byte extraction',len(data),flush=True)
    pinned(MEMBERS.parent/'tmp/geometry.so',contacts.qa.GEOMETRY)
    sys.path.insert(0,str(contacts.CONTACTS.parent/'million_data'))
    os.chdir(MEMBERS.parent)
    try:
        import boundary, geometry
    finally:
        os.chdir(work)
    support = contacts.rare_mask(work)
    contacts.load_contacts(work/'contacts.so')
    numbers = check_payloads(rows,data,geometry,boundary)
    vocab = {atomic_numbers[s] for s in freeze['vocabulary']}
    species = list(dict.fromkeys(i for r in rows[:plan.TIERS[0]] for i in numbers[r['uid']]))
    require(set(species)==vocab, 'missing core species')
    sets, files = {}, {}
    with TemporaryDirectory(dir=HOME,prefix='.ceiling-release-') as tmp:
        stage = Path(tmp)
        stage.chmod(0o700)
        for label,subset in populations(rows):
            summary = summarize(subset,numbers,vocab,freeze['core_quota'])
            sets[label] = summary
            files.update(publish(stage,label,subset,data,summary['sites']))
            print(label,summary['sites'],summary['composition_rank'],summary['rare_endpoints'],flush=True)
        manifest = dict(protocol='T-ceiling-v1',head='omat24',license=contacts.LICENSE,files=files,sets=sets,species=species,
                        sources=freeze['sources'],lineage=lineage,freeze_sha256=PIN,selection_sha256=freeze['selection_sha256'],
                        producer_sha256=digest(Path(__file__)),geometry_sha256=contacts.qa.GEOMETRY,rare_support=support,
                        frame_weight=1,epochs_are_permutations=True,
                        offsets='0-based frame: local, omat_ordinal: M5 OMat24, t_ordinal: M5 after 315276 MatPES; byte offsets 0-based',
                        scope='TRAIN-only. Internal monitor disjoint from scratch fits only. No DEV, no external generalization claim.')
        save(stage/'manifest.json',manifest)
        for p in stage.iterdir():
            p.chmod(0o400)
        stage.rename(plan.ROOT)
        plan.ROOT.chmod(0o500)
    print(digest(plan.ROOT/'manifest.json'),'manifest.json',flush=True)


if __name__=='__main__':
    main()
