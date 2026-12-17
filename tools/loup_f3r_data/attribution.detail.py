#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Exploratory cross-tabs, conditional on the frozen primary attribution receipt."""

import argparse
import csv
from itertools import combinations_with_replacement
from pathlib import Path
import re

from ase.data import atomic_numbers, chemical_symbols, covalent_radii
from ase.neighborlist import neighbor_list
import numpy as np

import attribution as primary
from attribution import DOCS, dev, million, require

PIN = '97f0de682627ef8bc0ad8085dfd1dc66135b56dd5c8f288cc9ddd9dc0d7d24cc'


def original_support(cache):
    # targeted_scan.init: first 131,072 OMat24 frames, presence per frame,
    # including a diagonal for each present element. No new TRAIN XYZ pass.
    old = dev.load(DOCS/'e24_development.json')['audit']['blocks']['omat24_million']['ledger']
    path = cache/'loup-f-million/data/omat24.csv'
    million.require_hash(path, old)
    counts = np.zeros(10000,dtype=int)
    with path.open(newline='') as f:
        data = csv.DictReader(f)
        for i in range(131072):
            row = next(data)
            require(int(row['frame']) == i, 'Wrong OMat24 prefix')
            species = sorted(atomic_numbers[s] for s in re.findall('[A-Z][a-z]?',row['reduced_formula']))
            for a,b in combinations_with_replacement(species,2):
                counts[100*a+b] += 1
    return counts


def witness(panel, selected, old, counts):
    """Recover all qualifying incident pair types, keeping each endpoint once."""
    offset = np.r_[0,panel.length.cumsum()]
    records = []
    for frame in np.unique(panel.frame[selected]):
        a = panel.atoms[frame]
        idx = np.flatnonzero(selected[offset[frame]:offset[frame+1]])
        z = a.numbers
        r = covalent_radii[z]
        # Same non-H geometry and Cordero radii as targeted_contacts.cpp.
        i,j,d = neighbor_list('ijd', a, np.nextafter(np.maximum(.8*r,.5),np.inf))
        ratio = d/(r[i]+r[j])
        take = (i != j) & (z[i] != 1) & (z[j] != 1) & ((d < 1) | (ratio <= .8))
        pair = 100*np.minimum(z[i],z[j])+np.maximum(z[i],z[j])
        hits = take & (old[pair] < 100)
        norm = np.linalg.norm(panel.ref[offset[frame]:offset[frame+1]],axis=1)
        endpoints = np.unique(i[hits & (norm[i] >= 5)])
        require(np.array_equal(endpoints,idx), f'Changed historical rare mask at {frame}')
        order = np.lexsort((j,z[j],ratio))
        for site in idx:
            cand = order[(take & (i == site))[order]]
            types = list(dict.fromkeys(int(k) for k in pair[cand] if old[k] < 100))
            k = types[0]
            records.append(dict(frame=frame, site=site, proxy=primary.pair_name(pair[cand[0]]),
                                witness=primary.pair_name(k), types=' '.join(map(primary.pair_name,types)),
                                original_frames=old[k], pair_parents=counts['pair'].get(k,0),
                                compressed_parents=counts['compressed'].get(k,0),
                                high_parents=counts['high'].get(k,0),
                                min_high_parents=min(counts['high'].get(t,0) for t in types)))
    return records


def strata(mask, panel, selected, force, audit, records):
    frame = panel.frame[selected]
    source = np.array([r['source_zero_based'].split(':')[0] for r in panel.rows])[frame]
    if mask == 'low':
        seen = np.isin(frame, audit['matpes_seen_frames'])
        yield 'source_formula', np.char.add(source,np.where(seen,':seen',':unseen'))
        yield 'near_zero', force < .01
        return
    unary = np.array([np.all(a.numbers == a.numbers[0]) for a in panel.atoms])[frame]
    yield 'unary', unary
    yield 'source', source
    yield 'force', primary.bins(force,[.1,.5,2,5,10,20])
    yield 'high', force >= 5
    yield 'species', np.array(chemical_symbols)[panel.z[selected]]
    if mask == 'rare':
        yield 'proxy_is_witness', np.array([r['proxy'] == r['witness'] for r in records])
        yield 'multiple_witness_types', np.array([' ' in r['types'] for r in records])
        for name in ('pair_parents','compressed_parents','high_parents','min_high_parents'):
            yield 'witness_'+name, primary.bins(np.array([r[name] for r in records]), [1,10,100])


def analyze(model, mask, panel, selected, force, groups, error, grace):
    frame = panel.frame[selected]
    per_seed = np.mean(error**2,axis=2)
    loss = per_seed.mean(axis=0)
    other = np.mean(grace**2,axis=1)
    shared = loss-error.var(axis=0,ddof=1).mean(axis=1)
    k = (len(frame)+99)//100
    worst = np.argsort(-per_seed,axis=1,kind='stable')[:,:k]
    repeat = np.bincount(worst.ravel(),minlength=len(frame)) == 3
    for field,levels in groups:
        for level in np.unique(levels):
            use = levels == level
            yield dict(model=model,mask=mask,field=field,level=level,sites=use.sum(),
                       formulas=len(np.unique(frame[use])),below_0p01=(use & (force < .01)).sum(),
                       RMSE=1000*np.sqrt(loss[use].mean()),GRACE=1000*np.sqrt(other[use].mean()),
                       SSE_eV2_A2=3*loss[use].sum(), SSE_share=loss[use].sum()/loss.sum(),
                       shared_share=shared[use].sum()/shared.sum(),
                       recurrent_sites=(use & repeat).sum(), recurrent_SSE_share=loss[use & repeat].sum()/loss.sum())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    cache = args.cache.resolve(strict=True)
    path = DOCS/'attribution.json'
    million.require_hash(path,PIN)
    receipt = dev.load(path)
    million.require_hash(Path(primary.__file__),receipt['script'])
    dev.check_files(DOCS,receipt['inputs'])
    archive = dev.archived_e24(cache/'loup-f3r-e100')
    panels = dev.panels(cache)
    counts = primary.support(cache,panels)
    old = original_support(cache)
    models = dict(primary.terminal(cache,panels,archive,'e100',100,'e100'))
    models.update(primary.terminal(cache,panels,archive,'angular-e24',24,'angular-e24'))
    reference = primary.reference(cache,panels)
    details, records = [], []
    for mask in ('low','general','rare'):
        key = dev.MASKS[mask]
        h = key[0]
        panel = panels[h]
        selected = panel.masks[(*key,'full')][0]
        force = np.linalg.norm(panel.ref[selected],axis=1)
        if mask == 'rare':
            records = witness(panel,selected,old,counts[h])
            require(len(records)==2529,'Incomplete witness reconstruction')
        groups = list(strata(mask,panel,selected,force,archive['audit'],records))
        for name,errors in models.items():
            details.extend(analyze(name,mask,panel,selected,force,groups,errors[h][:,selected],reference[h][selected]))
    args.out.mkdir()
    for name,rows in [('detail',details),('witness',records)]:
        dev.be.write_csv(args.out/f'attribution_{name}.csv',rows)
    dev.save(args.out/'attribution_detail.json',dict(primary=PIN, script=dev.sha256(Path(__file__)),
             historical_ledger=archive['audit']['blocks']['omat24_million']['ledger'],
             outputs={f.name:dev.sha256(f) for f in sorted(args.out.glob('*.csv'))}))


if __name__ == '__main__':
    main()
