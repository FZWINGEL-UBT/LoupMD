#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched high-pressure DFT stationarity probe, NOT WBM relaxation scores.

WBM-MatPES (https://arxiv.org/abs/2610.14891) CC BY 4.0, Alexandria:
https://alexandria.icams.rub.de/data/matpes/wbm/README.md
Only two pressure endpoints. Never use these structures for fitting.
"""

import argparse
import bz2
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from ase.units import GPa
from phonondb_pairs import BASE, boundary, digest, formula

ARCHIVES = {
    25: (8154, 'f1813e187e11924553d6ecd36cfcff6b166219e555da746e40cae7ab42617f1e'),
    150: (7473, 'fe060a39ca09df48dfeef0d96c1fe01eabc7a16eeb385e3782a0d3fce9547e3f'),
}
COHORTS = '938f7734ca7983fc231aefdfc946de2f83c8a0280d989124207fed9d22a2bc56'
EXTRA = {
    'loup-f2-data/protected-growth/random/omat24.csv':
        '862030e8a2ad5b93a3cfa401c0f72f77e9f2e8abae6f6d5bfe0ac9048138e3c3',
    'loup-f2-data/harmonic-dev/cart/index.csv':
        'adc93f637b264c857354e1628af30c6a7b2e6516b85a2310b6fd4c9e7cf912c8',
}


def require_file(path, pin):
    if digest(path) != pin:
        raise ValueError(f'wrong input: {path}')
    return path


def exclusions(root):
    # Superset of the two training recipes: even dropped rows and the
    # alternative selection arm are forbidden. Formula veto also prevents
    # exact, permuted and repeated-supercell matches with other IDs.
    vocab, parents, forms, _ = boundary(root)
    sources = json.loads((root / BASE / 'manifest.json').read_text())['inputs']
    files = {s['csv']['path']: s['csv']['sha256'] for s in sources.values()}
    tags = set()
    for path, pin in (files | EXTRA).items():
        with require_file(root / path, pin).open() as f:
            for row in csv.DictReader(f):
                forms.add(row['reduced_formula'])
                if 'parent' in row:
                    parents.add(row['parent'])
                m = re.match(r'agm\d+_(\w+?_\d+_spg\d+)_', row.get('uid', ''))
                if m:
                    tags.add(m[1])
    return vocab, parents, forms, tags


def collect(source, pressure, vocab, parents, forms):
    n, pin = ARCHIVES[pressure]
    path = source / f'matpes_P{pressure:03d}_test_00000.json.bz2'
    with bz2.open(require_file(path, pin)) as f:
        entries = json.load(f)['entries']
    if len(entries) != n:
        raise ValueError('incomplete pressure archive')
    counts = Counter(total=n)
    eligible = {}
    for j, entry in enumerate(entries):
        d = entry['data']
        sites = entry['structure']['sites']
        species = [a['species'][0]['element'] for a in sites]
        if any(len(a['species']) != 1 or a['species'][0]['occu'] != 1 for a in sites):
            raise ValueError('disordered site')
        if d['pressure_GPa'] != pressure or len(species) != d['nsites']:
            raise ValueError('pressure or atom count mismatch')
        key = formula(species), d['mat_id']
        if not vocab.issuperset(species):
            counts['vocabulary'] += 1
        elif key[1] in parents:
            counts['parent'] += 1
        elif key[0] in forms:
            counts['formula'] += 1
        elif key in eligible:
            raise ValueError(f'duplicate pressure parent {key}')
        else:
            eligible[key] = (j, entry, species)
    return eligible, dict(counts, eligible=len(eligible))


def ranking(key):
    return hashlib.sha256(('|'.join(('loup-f-pressure-dev1', *key))).encode()).digest()


def choose(data, cohorts):
    # One parent per formula, same parent at both P. Freeze a chemistry-
    # stratified development sample before reading any predictions. All
    # remaining parents are reserved, including unsupported reference rows.
    candidates = {}
    for key in sorted(data[25].keys() & data[150].keys(), key=ranking):
        candidates.setdefault(key[0], key)
    buckets = {}
    for key in candidates.values():
        z = {atomic_numbers[s] for s in data[25][key][2]}
        allowed = [i for i, cohort in enumerate(cohorts) if z <= cohort]
        if allowed:
            buckets[key] = allowed
    # Spread the comparison over up to eight stock release bundles. Pick
    # cohorts by uncovered chemistry count, break ties by frozen ordinal.
    selected = []
    remaining = dict(buckets)
    for _ in range(8):
        if not remaining:
            break
        hits = Counter(i for ids in remaining.values() for i in ids)
        best = min(hits, key=lambda i: (-hits[i], i))
        keys = [k for k, ids in remaining.items() if best in ids][:16]
        for k in keys:
            selected.append((k, best))
            del remaining[k]
        remaining = {k: [i for i in ids if i != best] for k, ids in remaining.items()
                     if len(ids) > 1 or ids[0] != best}
    if not selected:
        raise ValueError('no matched pressure pairs')
    return selected, {'common_formula_parent': len(candidates), 'covered': len(buckets), 'chosen': len(selected)}


def values(x):
    return ' '.join(format(v, '.17g') for v in x)


def emit(xyz, j, item, pressure):
    source_row, entry, species = item
    d, s = entry['data'], entry['structure']
    lattice = np.array(s['lattice']['matrix'])
    vol = abs(np.linalg.det(lattice))
    if not all(s['lattice']['pbc']) or not np.isclose(vol/len(species), d['volume_per_atom_dft'], rtol=1e-10):
        raise ValueError('volume or boundary mismatch')
    if entry['energy'] != d['energy_total'] or entry['correction'] != 0:
        raise ValueError('unexpected corrected enthalpy')
    # The release stores H, NOT internal energy. Pressure is imposed, not
    # a reported six-component DFT stress; never write a synthetic tensor.
    energy = entry['energy'] - pressure*GPa*vol
    xyz.write(f'{len(species)}\nLattice="{values(lattice.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
              f'energy={energy:.17g} pbc="T T T"\n')
    for element, site in zip(species, s['sites'], strict=True):
        xyz.write(f"{element} {values(site['xyz'])} {values(site['properties']['forces'])}\n")
    return {'frame': j, 'source_row': source_row, 'pressure_GPa': pressure, 'atoms': len(species),
            'volume_A3': vol, 'enthalpy_eV': entry['energy'], 'prototype': d['prototype_id']}


def prepare(root, source, plan, out):
    vocab, parents, forms, tags = exclusions(root)
    spec = json.loads(require_file(plan, COHORTS).read_text())['density_cap20']
    cohorts = [set(c['elements']) for c in spec['cohorts']]
    data, audit = {}, {}
    for p in ARCHIVES:
        data[p], audit[str(p)] = collect(source, p, vocab, parents, forms)
    pairs, audit['pairs'] = choose(data, cohorts)
    out.mkdir()
    rows = []
    with (out / 'pressure.xyz').open('x') as xyz:
        for (form, parent), cohort in pairs:
            for p in ARCHIVES:
                rec = emit(xyz, len(rows), data[p][form, parent], p)
                rows.append(dict(rec, formula=form, parent=parent, cohort=cohort,
                                 seen_omat_tag=int(rec['prototype'] in tags)))
    with (out / 'frames.csv').open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    audit['sha256'] = {name: digest(out/name) for name in ('pressure.xyz', 'frames.csv')}
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'source', 'plan', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.root, args.source, args.plan, args.out)
