#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze a TRAIN-only OMat24 parent sample from signed M5 metadata, before prediction.

Barroso-Luque et al., arXiv:2410.12771. No panel, validation or monitoring inputs.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import heapq
import json
import os
from pathlib import Path

from scale_base import HOME, RELEASE, ORDINARY, PROTECTED, MP, ADD3, ADD5, require, pinned, digest

M5 = 'cf9e3c0c78883fbf68079a4d7107e57500901b1b7148a6bb4cc48c2d79e3c7a4'
END = ORDINARY+ADD3+ADD5
FILES = ('ordinary.xyz','add3.xyz','add5.xyz','protected.xyz')
COLUMNS = 'additions origin frame uid parent sites frame_sha256 file byte_offset bytes'.split()


def load(path, sha):
    return json.loads(pinned(path,sha).read_text())


def save(path, data):
    with path.open('x') as out:
        json.dump(data,out,sort_keys=True,allow_nan=False,indent=2)
        out.write('\n')
    print(path,digest(path),flush=True)


def records(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def release():
    manifest = load(RELEASE/'manifest.json',M5)
    files = manifest['files']
    require(tuple(manifest['tiers']['5M']['omat_order'])==FILES and
            [files[k]['frames'] for k in FILES]==[ORDINARY,ADD3,ADD5,PROTECTED] and
            files['index.csv']['frames']==END+PROTECTED,'wrong signed M5 order')
    return files


def rank(parent):
    return hashlib.sha256(b'F3R-rotation-dose-v1\0'+parent).digest(),parent


def select(index,sha):
    # Only the parent field and signed block boundaries enter the sampling frame.
    old,extra,tail = Counter(),Counter(),Counter()
    h = hashlib.sha256()
    with index.open('rb') as f:
        header = next(f)
        require(header.split(b',')[4]==b'parent','parent field')
        h.update(header)
        for counts,n in ((old,ORDINARY),(extra,ADD3+ADD5),(tail,PROTECTED)):
            for _ in range(n):
                raw = next(f)
                h.update(raw)
                counts[raw.split(b',',5)[4]] += 1
        require(not f.read(1) and h.hexdigest()==sha,'unsigned TRAIN ledger')
    excluded = [k for p,k in extra.items() if p not in old]
    population = Counter(n+extra[p] for p,n in old.items())
    require(len(old)==1474556 and Counter(old.values())=={1:1474555,5:1} and
            (len(excluded),sum(excluded))==(149634,318088) and population[3]==1073202 and
            sum(n*k for n,k in population.items())==4137311,'parent eligibility disagreement')
    counts = Counter(k for p,k in extra.items() if old[p]==1 and p not in tail)
    require(set(counts)=={1,2,3},'wrong addition strata')
    chosen = {}
    for k in sorted(counts):
        parents = (p for p,n in extra.items() if n==k and old[p]==1 and p not in tail)
        chosen.update((p,k) for p in heapq.nsmallest(512,parents,key=rank))
    require(len(chosen)==sum(min(n,512) for n in counts.values()),'selection size')
    return chosen,dict(ordinary_parent_sizes=population,eligible=counts,selected=Counter(chosen.values()),
                       protected_only_parent_additions=sum(excluded))


def freeze():
    files = release()
    index = RELEASE/'index.csv'
    sha = files['index.csv']['sha256']
    chosen,summary = select(index,sha)
    print('TRAIN parent eligibility',summary,flush=True)
    rows = []
    with index.open('rb') as f:
        columns = next(f).decode().strip().split(',')
        for i,raw in enumerate(f):
            parent = raw.split(b',',5)[4]
            if parent not in chosen:
                continue
            item = dict(zip(columns,raw.decode().strip().split(','),strict=True))
            require(int(item['frame'])==i<END and item['uid'].startswith(item['parent']+'_') and
                    item['file']==FILES[int(i>=ORDINARY)+int(i>=ORDINARY+ADD3)],'wrong selected frame')
            rows.append(dict(additions=chosen[parent],origin='old' if i<ORDINARY else 'added',
                             **{k:item[k] for k in COLUMNS[2:]}))
    rows.sort(key=lambda r:(r['additions'],r['parent'],r['origin']=='added',r['uid']))
    require(Counter(r['parent'].encode() for r in rows if r['origin']=='added')==chosen and
            Counter(r['parent'].encode() for r in rows if r['origin']=='old')==dict.fromkeys(chosen,1) and
            len({r['uid'] for r in rows})==len(rows),'incomplete family')
    path = Path('families.csv')
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,COLUMNS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    summary['sites'] = {k:{g:sum(int(r['sites']) for r in rows if r['additions']==k and r['origin']==g)
                           for g in ('old','added')} for k in (1,2,3)}
    save(Path('freeze.json'),dict(**summary,frames=len(rows),release=M5,index=sha,selection=digest(path),
         uids=hashlib.sha256(''.join(r['uid']+'\n' for r in rows).encode()).hexdigest(),script=digest(Path(__file__))))


def family_rows(freeze_sha):
    receipt = load(Path('freeze.json'),freeze_sha)
    require(receipt['release']==M5 and receipt['index']==release()['index.csv']['sha256'],'wrong TRAIN freeze')
    return records(pinned(Path('families.csv'),receipt['selection']))


def extract(freeze_sha):
    # Only after the UID order has been committed, read the selected TRAIN payloads.
    rows = family_rows(freeze_sha)
    xyz = Path('families.xyz')
    with ExitStack() as stack, xyz.open('xb') as out:
        source = {k:stack.enter_context((RELEASE/k).open('rb')) for k in FILES[:3]}
        for r in rows:
            f = source[r['file']]
            f.seek(int(r['byte_offset']))
            block = f.read(int(r['bytes']))
            require(hashlib.sha256(block).hexdigest()==r['frame_sha256'] and
                    ('sid='+r['uid']).encode() in block.split(b'\n',2)[1].split() and
                    int(block.split(b'\n',1)[0])==int(r['sites']),'TRAIN payload changed')
            out.write(block)
    save(Path('families.json'),dict(freeze=freeze_sha,xyz=digest(xyz),frames=len(rows)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','extract'))
    cli.add_argument('--freeze',help='signed freeze.json digest for extraction')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()) and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='' and bool(args.freeze)==(args.stage=='extract'),
            'private CPU-only workspace and required pin')
    if args.stage=='freeze':
        freeze()
    else:
        extract(args.freeze)
