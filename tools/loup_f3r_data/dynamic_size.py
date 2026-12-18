#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""D3 feasibility only: no per-frame decisions written and no XYZ output.

OMat24 (Barroso-Luque et al., https://arxiv.org/abs/2410.12771), CC BY 4.0.
"""

import argparse
import csv
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

from scale_base import HOME, RELEASE, FIELDS, ADD3, ORDINARY, PROTECTED, digest, pinned, require, save
from dynamic_release import DEST, LINEAGE

SEED = 'loup-f3r-D3-size-v1:'


def rank(domain, uid):
    return int.from_bytes(hashlib.sha256((SEED+domain+':'+uid).encode()).digest(), 'big')


def count(r):
    sites, low, high = map(int,(r[7],r[21],r[22]))
    return dict(frames=1, atoms=sites, low_sites=low, high_sites=high, quiet_frames=int(2*low >= sites))


def measure(release):
    available, slots = defaultdict(list), defaultdict(list)
    stock, base = Counter(), Counter()
    with pinned(DEST/'index.csv', release['files']['index.csv']['sha256']).open() as ds, \
         pinned(DEST/'lineage.csv',release['files']['lineage.csv']['sha256']).open() as ls:
        idx, meta = csv.reader(ds), csv.reader(ls)
        require(next(idx)==FIELDS and next(meta)==LINEAGE.split(','), 'dynamic schema')
        for r, line in zip(idx, meta, strict=True):
            require(line[0] == r[0] and line[2] in ('repeat','novel'), 'bad lineage')
            available[int(r[7])].append((line[2]!='novel', rank('incoming', r[3]), r[3], r))
    with pinned(RELEASE/'index.csv', release['scale_index_sha256']).open() as f:
        rows = csv.reader(f)
        require(next(rows)==FIELDS, 'M3 schema')
        for r in rows:
            if r[24] == 'add5.xyz':
                continue
            require(r[24] in ('add3.xyz','ordinary.xyz','protected.xyz'), 'unrecognized stream')
            base.update(count(r))
            if r[24] != 'add3.xyz':
                continue
            n = int(r[7])
            stock[n] += 1
            if n not in available:
                continue
            # Bounded max-heap: lowest SHA-256 ranks, never rank by labels,
            # prevalence, chemistry, density, or previous exposure count.
            heap = slots[n]
            item = (-rank('outgoing', r[3]), -int(r[0]), r)
            if len(heap) < len(available[n]):
                heapq.heappush(heap,item)
            elif item > heap[0]:
                heapq.heapreplace(heap,item)
    require(base['frames']==ORDINARY+ADD3+PROTECTED and sum(stock.values())==ADD3, 'wrong M3 exposure')
    lost, gain, support = Counter(), Counter(), Counter()
    groups, removed = defaultdict(Counter), Counter()
    h = hashlib.sha256()
    sizes = {}
    for n in sorted(available):
        dynamic = sorted(available[n])
        choices = sorted(slots[n], reverse=True)
        sizes[n] = dict(candidates=len(dynamic), add3=stock[n], matched=len(choices))
        require(len(choices)==min(stock[n],len(dynamic)), 'not maximal within size')
        for (repeat,_,uid,incoming),(_,_,outgoing) in zip(dynamic,choices):
            relation = 'repeat' if repeat else 'novel'
            require(incoming[7]==outgoing[7] and ORDINARY <= int(outgoing[0]) < ORDINARY+ADD3, 'illegal replacement')
            h.update(f'{outgoing[0]},{outgoing[3]},{uid}\n'.encode())
            lost.update(count(outgoing))
            gain.update(count(incoming))
            removed[outgoing[17]] += 1
            support[relation] += 1
            groups[relation][incoming[17]] += 1
    delta = {key:gain[key]-value for key,value in lost.items()}
    require(delta['frames']==delta['atoms']==0, 'unmatched size')
    return dict(matched=gain['frames'], unmatched=release['frames']-gain['frames'], received=gain, displaced=lost,
                support=support, by_source=groups, removed_sources=removed, by_size=sizes, delta=delta,
                m3_omat24=base, projected_omat24={k:base[k]+delta[k] for k in base}, projection_sha256=h.hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release_sha256')
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    release = json.loads(pinned(DEST/'release.json', args.release_sha256).read_text())
    result = measure(release)
    result.update(scope='Feasibility only: no D3 dataset, no training or selection', release_sha256=args.release_sha256,
                  script_sha256=digest(Path(__file__)), seed=SEED, index_sha256=release['scale_index_sha256'])
    path = args.out.resolve()
    require(path.parent==HOME and not path.exists(), 'need new private results directory')
    path.mkdir(mode=0o700)
    save(path/'size.json',result)
    print(digest(path/'size.json'),'size.json',result['matched'],result['support'],result['delta'])
