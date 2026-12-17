#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Coverage and native draw sensitivity of the TRAIN union guard. No XYZ input."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

from ase.data import atomic_numbers, chemical_symbols

from integrity import HEADS, TRAIN, digest, million, require

ROOT = Path('/mnt/homes/zwingel/loup-f3r-integrity')
GUARD = '35f97a556a7de8b7eafafb4e1f3eaa30bbca42585cc6340bed6a4ab539cfd7dc'
UNARY = re.compile('[A-Z][a-z]?1')
SPECIES = re.compile('([A-Z][a-z]?)([0-9]+)')


def checked(path,sha):
    h = hashlib.sha256()
    with path.open('rb',buffering=1<<20) as f:
        def lines():
            for raw in f:
                h.update(raw)
                yield raw.decode()
        rows = csv.reader(lines())
        yield next(rows)
        yield from rows
    require(h.hexdigest()==sha,path.name)


def coverage(before,loss,group):
    out = {}
    for kind in ('element','unary','pair'):
        total = sum((before[h,kind] for h in group),Counter())
        removed = sum((loss[h,kind] for h in group),Counter())
        require(all(total[k]>=v for k,v in removed.items()),kind)
        after = total-removed
        gone = sorted(total.keys()-after.keys())
        weakest = sorted(after,key=lambda k:(after[k],k))[:8]
        detail = dict(before=len(total),after=len(after),lost={k:total[k] for k in gone},
                      weakest={k:after[k] for k in weakest})
        if kind=='pair':
            def ordered(counts):
                return sum(1 if a==b else 2 for a,b in (k.split('-') for k in counts))
            detail.update(ordered_before=ordered(total),ordered_after=ordered(after))
        else:
            detail.update(frames={k:after[k] for k in sorted(total)})
        out[kind]=detail
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    out = cli.parse_args().out.resolve()
    require(out.parent==ROOT and not out.exists(),'need a fresh receipt path')
    guard = ROOT/'guard-v1'
    index = ROOT/'v1'
    million.require_hash(guard/'integrity.guard.json',GUARD)
    report = json.loads((guard/'integrity.guard.json').read_text())
    million.require_hash(index/'integrity.json',report['integrity'])
    sha = json.loads((index/'integrity.json').read_text())['sha256']
    before = {(h,k):Counter() for h in HEADS for k in ('element','unary','pair')}
    loss = {k:Counter() for k in before}
    rows = checked(index/'support.csv',sha['support.csv'])
    next(rows)
    for h,kind,key,_,n in rows:
        if kind=='formula' and UNARY.fullmatch(key):
            before[h,'unary'][key[:-1]]=int(n)
        elif kind=='element':
            before[h,kind][chemical_symbols[int(key)]]=int(n)
        elif kind=='pair':
            a,b = divmod(int(key),100)
            before[h,kind][chemical_symbols[a]+'-'+chemical_symbols[b]]=int(n)
    rows = checked(guard/'guard.csv',report['guard']['guard_sha256'])
    next(rows)
    veto = {(block,int(i)):int(bits) for block,i,_,bits,_ in rows}
    rows = checked(index/'frames.csv',sha['frames.csv'])
    fields = next(rows)
    nidx,lidx,cidx = (fields.index(k) for k in ('sites','low_sites','nonH_sub_A'))
    initial = Counter()
    kept = Counter()
    nonH = Counter()
    eligible = replayable = 0
    for row in rows:
        block = row[0]
        i = initial[block]
        initial[block]+=1
        drop = veto.pop((block,i),0)
        if float(row[cidx]):
            nonH[block]+=1
        if block=='bp100' and 2*float(row[lidx])>=float(row[nidx]):
            eligible+=1
            replayable+=not drop
        if not drop:
            kept[block]+=1
            continue
        h,formula = row[2],row[9]
        comp = {s:int(n) for s,n in SPECIES.findall(formula)}
        z = sorted(comp,key=atomic_numbers.__getitem__)
        copies,remainder = divmod(int(float(row[nidx])),sum(comp.values()))
        require(len(comp)>0 and remainder==0 and copies and i==int(row[1]),formula)
        loss[h,'element'].update(z)
        if len(z)==1:
            loss[h,'unary'][z[0]]+=1
        for a,b in itertools.combinations_with_replacement(z,2):
            if a!=b or comp[a]*copies>=2:
                loss[h,'pair'][a+'-'+b]+=1
    require(not veto and eligible==132602,'veto/low mismatch')
    for b in TRAIN:
        g = report['guard']['groups'][b]
        require(kept[b]==g['population']['frames']-g['either']['frames'],b)
    protected = sum(kept[b] for b in TRAIN[3:])
    other = sum(kept[b] for b in TRAIN[1:3])
    replay = 65536
    draws = 1048576
    fill = draws-replay-protected-kept['bp100']
    require(0<=fill<=other and draws<=sum(kept.values()) and replay<=replayable,'draw infeasible')
    result = dict(guard=GUARD,source=digest(Path(__file__)),retained=kept,nonH_sub_A_before=nonH,
                  low_before=eligible,low_after=replayable,replay=replay,protected=protected,ordinary=other,fill=fill,
                  coverage={k:coverage(before,loss,HEADS if k=='all' else [k]) for k in (*HEADS,'all')})
    with out.open('x') as f:
        f.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(digest(out))


if __name__=='__main__':
    main()
