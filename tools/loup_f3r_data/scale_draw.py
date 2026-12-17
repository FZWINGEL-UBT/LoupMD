#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze M3 ⊂ M5, independent of labels within the accepted static pool."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import scale_base as base
from scale_base import WORK, ADD3, ADD5, require, pinned, digest, save
from scale_scan import BOUNDARY, SCAN, DTYPE

SEED = 0xF3_2026_0018
LIMIT = 4
TEMPS = (300,500,1000)


def rank(x):
    # SplitMix64 finalizer (Steele, Lea & Flood, OOPSLA 2014); all ties
    # resolved by canonical member/key or AGM number, never by a label.
    x = x.astype(np.uint64) + SEED
    x = (x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x = (x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)


def within(group):
    first = np.empty(len(group),dtype=bool)
    first[0] = True
    first[1:] = group[1:] != group[:-1]
    i = np.arange(len(group),dtype=np.int32)
    return i - np.maximum.accumulate(np.where(first,i,0))


def pool():
    meta = json.loads((SCAN/'inventory.json').read_text())
    require(meta['config']['code']['scale_scan.py'] == digest(Path(__file__).with_name('scale_scan.py')), 'scan code')
    data = np.empty(meta['counts']['candidate'],dtype=DTYPE)
    start = 0
    for j,pin in enumerate(meta['receipts']):
        path = SCAN/f'{j:04d}.json'
        r = json.loads(pinned(path,pin).read_text())
        require(r['contract'] == meta['contract'], 'mixed scan')
        rows = np.fromfile(pinned(path.with_suffix('.bin'),r['sha256']),dtype=DTYPE)
        require(len(rows) == r['counts'].get('candidate',0) and np.all(rows['shard'] == j), j)
        data[start:start+len(rows)] = rows
        start += len(rows)
    require(len(data) == start and len(meta['receipts']) == 1408, 'incomplete scan')
    return data,meta


def overlay(boundary,sha):
    folder = base.HOME/'loup-f3r-scale-overlay-v1'
    meta = json.loads(pinned(folder/'manifest.json',sha).read_text())
    require(meta['boundary_sha256'] == boundary, 'supplement boundary drift')
    forms = pinned(folder/'forms.txt',meta['forms_sha256']).read_text().splitlines()
    require(len(forms) == meta['forms'] and forms == sorted(set(forms)) and all(forms), 'supplement schema')
    return set(forms)


def veto(tickets,boundary,sha):
    # This is a subtractive projection only. Never expand the allow-list or
    # condition a draw on upstream E/F/S. A formula blocks its entire parent.
    forms = overlay(boundary,sha)
    pinned_meta = json.loads(pinned(BOUNDARY/'boundary.json',boundary).read_text())
    with pinned(BOUNDARY/'parents.csv',pinned_meta['parents_sha256']).open() as f:
        rows = csv.reader(f)
        require(next(rows) == ['parent','reduced_formula','sites','stem','tag'], 'lineage schema')
        blocked = np.fromiter((int(p[3:]) for p,form,_,_,_ in rows if form in forms),dtype=np.uint32)
    keep = ~np.isin(tickets['pid'],blocked)
    rejected = int(len(keep)-keep.sum())
    return (tickets[keep] if rejected else tickets),dict(sha256=sha,forms=len(forms),blocked_parents=len(blocked),
                                                        rejected_tickets=rejected)


def prior():
    folder = WORK/'base'
    manifest = json.loads((folder/'base.json').read_text())
    require(manifest['curation'] == base.G_PIN, 'G drift')
    result = {}
    for name in ['ordinary.csv','protected.csv']:
        path = pinned(folder/name,manifest['files'][name]['sha256'])
        with path.open('rb') as f:
            for row in f:
                fields = row.split(b',')
                if fields[18] != b'241018':
                    continue
                k = TEMPS.index(int(fields[17].split(b'-')[1]))
                pid = int(fields[4][3:])
                result[pid,k] = result.get((pid,k),0) + 1
    require(sum(result.values()) == 1638349, 'prior temperature doses')
    return result


def draw(tickets, prior_counts, target):
    # Sampling is independent of LMDB key iteration order. In each duplicate
    # domain retain at most the lowest member/key, even for chained aliases.
    raw_id = (tickets['shard'].astype(np.uint64)<<32) | tickets['key']
    canonical = np.argsort(raw_id,kind='stable')
    ok = np.ones(len(tickets),dtype=bool)
    duplicates = {}
    for field in ('uid','mic','xyz','grid'):
        values = tickets[field][canonical]
        order = np.argsort(values,kind='stable')
        ordered = values[order]
        bad = canonical[order[1:][ordered[1:] == ordered[:-1]]]
        duplicates[field] = len(bad)
        ok[bad] = False
        del values,order,ordered,bad
    usable = np.flatnonzero(ok)
    require(len(usable) >= target, ('insufficient unique tickets',len(usable)))
    p = tickets['pid'][usable].astype(np.uint64)
    temp = tickets['temp'][usable]
    code = p*3 + temp
    g = np.zeros(int(code.max())+1,dtype=np.int32)
    for (pid,t),count in prior_counts.items():
        k = pid*3+t
        if k < len(g):
            g[k] = count
    # Water-fill temperature counts conditional on available rows. First draw
    # a previously absent temperature, then prefer the least-exposed bucket.
    keyrank = rank(raw_id[usable])
    by_temp = np.lexsort((raw_id[usable],keyrank,code))
    dose = g[code]
    dose[by_temp] += within(code[by_temp])
    by_parent = np.lexsort((raw_id[usable],keyrank,rank(code),dose,p))
    pid = p[by_parent]
    rounds = within(pid)
    outer = np.lexsort((pid,rank(pid),rounds))
    available = np.bincount(rounds).tolist()
    require(rounds[outer[target-1]] < LIMIT, ('exposure limit',available))
    take = usable[by_parent[outer[:target]]]
    selected = tickets[take]
    return selected,dict(available_by_round=available, unique=int(ok.sum()), disjoint_rejections=duplicates,
                         maximum_additions=int(rounds[outer[target-1]])+1)


def summary(rows):
    _, counts = np.unique(rows['pid'],return_counts=True)
    by_temp = np.bincount(rows['temp'],minlength=3)
    return dict(frames=len(rows), parents=len(counts), exposures=np.bincount(counts).tolist(),
                atoms=int(rows['sites'].sum()), max_sites=int(rows['sites'].max()),
                temperatures=dict(zip(TEMPS,by_temp.tolist(),strict=True)))


def main():
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay_sha256')
    args = parser.parse_args()
    tickets,meta = pool()
    tickets,extra = veto(tickets,meta['config']['boundary'],args.overlay_sha256)
    print('Overlay',extra,flush=True)
    selected,stats = draw(tickets,prior(),ADD3+ADD5)
    takes = WORK/'selected.bin'
    selected.tofile(takes)
    receipt = dict(seed=SEED,limit=LIMIT,script=digest(Path(__file__)),inventory=digest(SCAN/'inventory.json'),
                   contract=meta['contract'],overlay=extra,stats=stats,selected=digest(takes),
                   M3=summary(selected[:ADD3]),M5=summary(selected))
    save(WORK/'draw.json',receipt)
    print(receipt,flush=True)


if __name__ == '__main__':
    main()
