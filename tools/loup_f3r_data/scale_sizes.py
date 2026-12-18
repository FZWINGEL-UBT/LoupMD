#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Reconcile exact cell sizes from signed G, admission and draw sidecars only.

No raw TRAIN, XYZ, DEV or test scans. Count physical site n (not atom-row
number, index bucket, parent or reduced formula size) once per structure.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scale_base import (ADD3,ADD5,G,MP,ORDINARY,PROTECTED,RELEASE,WORK,digest,pinned,require,save)
from scale_draw import overlay, pool
from scale_scan import BOUNDARY, DTYPE


def describe(hist):
    n = sum(hist.values())
    atoms = sum(k*v for k,v in hist.items())
    return dict(records=n,sites=atoms,minimum=min(hist),maximum=max(hist),
                two_to_nine=sum(hist[k] for k in range(2,10)),by_sites=dict(sorted(hist.items())))


def numeric(data):
    return Counter({k:int(n) for k,n in enumerate(np.bincount(data)) if n})


def main(sha,out):
    manifest = json.loads(pinned(RELEASE/'manifest.json',sha).read_text())
    g = json.loads(pinned(G/'curation.json',manifest['G_sha256']).read_text())
    draw = manifest['draw']
    hist = defaultdict(Counter)
    agm = set()
    # Independent upstream trace uses a head-local 0-based index. The OMat
    # protected suffix is not the final 229325 rows of either additions file.
    with pinned(G/'index.csv',g['index']['sha256']).open() as f:
        for r in csv.DictReader(f):
            n = int(r['sites'])
            if r['head'] == 'matpes':
                hist['G_matpes'][n] += 1
                continue
            require(r['head'] == 'omat24',r['head'])
            name = 'G_ordinary' if int(r['index']) < ORDINARY else 'G_protected'
            source = '251210_dynamic' if r['block'] == 'random' else '241018_static'
            hist[name][n] += 1
            hist[name+'_'+source][n] += 1
            if source == '241018_static':
                agm.add(r['parent'])
                hist['G_static'][n] += 1
    require(len(agm) == 1633007, 'G static parent denominator')
    policy = json.loads(pinned(BOUNDARY/'boundary.json',manifest['boundary_sha256']).read_text())
    denied = overlay(manifest['boundary_sha256'],manifest['overlay_sha256'])
    with pinned(BOUNDARY/'parents.csv',policy['parents_sha256']).open() as f:
        for r in csv.DictReader(f):
            require(r['parent'] in agm, 'orphan parent')
            hist['authorized_parents'][int(r['sites'])] += 1
            if r['reduced_formula'] not in denied:
                hist['post_overlay_parents'][int(r['sites'])] += 1
    del agm
    tickets,receipt = pool()
    require(receipt['contract'] == draw['contract'], 'candidate contract')
    hist['eligible_before_overlay'] = numeric(tickets['sites'])
    del tickets
    chosen = np.fromfile(pinned(WORK/'selected.bin',draw['selected']),dtype=DTYPE)
    hist['M3_increment'] = numeric(chosen[:ADD3]['sites'])
    hist['M5_increment'] = numeric(chosen[ADD3:]['sites'])
    # Cross-check actual file names, header-based column positions, sites,
    # global OMat index, and the tier seam against the published row ledger.
    mapping = {'ordinary.xyz':'G_ordinary','protected.xyz':'G_protected',
               'add3.xyz':'M3_increment','add5.xyz':'M5_increment'}
    actual = defaultdict(Counter)
    h = hashlib.sha256()
    with (RELEASE/'index.csv').open('rb',buffering=4<<20) as f:
        head = next(f)
        h.update(head)
        keys = head.decode().strip().split(',')
        frame,sites,file = (keys.index(k) for k in ('frame','sites','file'))
        for i,line in enumerate(f):
            h.update(line)
            row = line.split(b',')
            name,n = mapping[row[file].decode()],int(row[sites])
            require(int(row[frame]) == i, ('global index',i))
            if ORDINARY <= i < ORDINARY+ADD3+ADD5:
                require(n == chosen['sites'][i-ORDINARY] and name == ('M3_increment' if i < ORDINARY+ADD3 else 'M5_increment'),
                        ('tier seam',i))
            actual[name][n] += 1
    require(h.hexdigest() == manifest['files']['index.csv']['sha256'], 'published index')
    for key,name in mapping.items():
        counts = describe(actual[name])
        require(actual[name] == hist[name] and counts['records'] == manifest['files'][key]['frames']
                and counts['sites'] == manifest['blocks'][key]['atoms'],name)
    require(sum(hist['G_matpes'].values()) == MP and sum(hist['G_protected'].values()) == PROTECTED, 'G tiers')
    hist['M3_total'] = hist['G_matpes']+hist['G_ordinary']+hist['G_protected']+hist['M3_increment']
    hist['M5_total'] = hist['M3_total']+hist['M5_increment']
    counts = {k:describe(v) for k,v in hist.items()}
    for name in ('3M','5M'):
        tier = manifest['tiers'][name]
        v = counts['M'+name[0]+'_total']
        require((v['records'],v['sites']) == (tier['frames'],tier['atoms']), name)
    summary = dict(script=digest(Path(__file__)),manifest_sha256=sha,draw_sha256=manifest['draw_sha256'],
                   index_sha256=h.hexdigest(),G_index_sha256=g['index']['sha256'],static_G_parents=1633007,
                   scope='All G static rows precede the new vetoes. No inference about unfiltered archive sizes. '
                         'Parent distributions count one authorized parent, others count frames. M5 increment excludes M3.',
                   histograms=counts)
    save(out,summary)
    print({k:(v['records'],v['sites'],v['minimum'],v['two_to_nine']) for k,v in counts.items()},flush=True)
    print(digest(out),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest_sha256')
    main(p.parse_args().manifest_sha256,WORK/'sizes.json')
