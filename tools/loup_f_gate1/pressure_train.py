#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched MatPES force/stress replay from Alexandria's separate 50 GPa hull.

Cavignac et al., https://doi.org/10.1088/2515-7639/ae6620, CC BY 4.0
https://alexandria.icams.rub.de/data/matpes/p050/convex_hull.json.bz2
Filtered and converted to extxyz. No energies: avoid pressure-dependent
enthalpy and reference conventions. WBM-MatPES (arXiv:2610.14891) is
used only to veto identities; no test labels enter sampling or training.
"""

import argparse
import bz2
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from phonondb_pairs import BASE, boundary, digest, formula, shape
from prepare_matpes import stress_kbar_to_ase
from pressure_dev import ARCHIVES, EXTRA, require_file

HULL = '72e83f2e9126c4b249c4d01afafc25ab60378ff3ef4dab49eb14afe5718aeefa'
REPLAY = '88977c45ab11c74f59fbef8f4ed59bd3c15f0f5abf7459190087018ae51b52b1'
VETO = '0cc144da28394b0f30e9f3c65c3f5967e07a24182f71fc58c5169bef924596a4'
WBM = {
    'wbm_test_00000': 'cab1af75bec334d5990b1104afdb37d0c636f50dfdb9fd104ccfd3bb6c9f63de',
    'wbm_test_00001': '6c00367d68fbfc497319dd98bcc406b6581e5ec16dbad1afef7dc3e5964f4eb1',
    'P025_test_00000': ARCHIVES[25][1],
    'P050_test_00000': 'c263412614dae76c5d62f05d1410c2b1024e40b51b60cf66b8626bc61f76737c',
    'P075_test_00000': '64cc42d1b1d07e0ff277a6c49982ab77b18a869a4d32a6df53094fa2fdc74439',
    'P100_test_00000': '632c565e5267b6d8886cf1362225122dd55016ebbb60940fc3d530d44bac4dc7',
    'P125_test_00000': 'bd1e0d45de0025d5676ad5435aed50362c7c37804413c40e234136922201c530',
    'P150_test_00000': ARCHIVES[150][1],
}
SEATS = 8192
STRESS = '5bd7a361c2e291a2571db3b6369e5529ea874fa5b8574d95c33ea0e271254bd8'


def entries(path, pin):
    # The pinned archives store a single long array. Keep only the current
    # record resident, rather than materializing GB of Python objects.
    dec = json.JSONDecoder()
    with bz2.open(require_file(path, pin), 'rt', encoding='utf8') as f:
        prefix = '{"entries": ['
        if f.read(len(prefix)) != prefix:
            raise ValueError(f'unexpected archive: {path}')
        block, i = '', 0
        while True:
            if len(block) - i < 65536:
                block, i = block[i:] + f.read(1 << 20), 0
            try:
                item, end = dec.raw_decode(block, i)
            except json.JSONDecodeError:
                more = f.read(1 << 20)
                if not more:
                    raise
                block, i = block[i:] + more, 0
                continue
            yield item
            if end + 2 >= len(block):
                block, end = block[end:] + f.read(65536), 0
            if block.startswith(']}', end) and not block[end+2:].strip() and not f.read(1):
                return
            if not block.startswith(', ', end):
                raise ValueError(f'unexpected record boundary: {path}')
            i = end + 2


def identity(entry):
    d = entry['data']
    sites = entry['structure']['sites']
    if any(len(s['species']) != 1 or s['species'][0]['occu'] != 1 for s in sites):
        raise ValueError('disordered site')
    symbols = [s['species'][0]['element'] for s in sites]
    return d['mat_id'], formula(symbols), d['prototype_id']


def veto(wbm, out):
    rows = {identity(e) for tag, pin in WBM.items()
            for e in entries(wbm / f'matpes_{tag}.json.bz2', pin)}
    with out.open('x') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['parent', 'formula', 'tag'])
        writer.writerows(sorted(rows))
    require_file(out, VETO)


def restrictions(root, index):
    vocab, parents, forms, shapes = boundary(root)
    tags = set()
    with require_file(index, VETO).open() as f:
        for r in csv.DictReader(f):
            parents.add(r['parent'])
            forms.add(r['formula'])
            tags.add(r['tag'])
    # Protect the harmonic panel and all input parents, even if a geometry
    # was dropped during deduplication. Repeated chemistry is intentional;
    # record it separately from formulas new to both training recipes.
    old = set()
    manifest = json.loads((root / BASE / 'manifest.json').read_text())
    pins = {s['csv']['path']: s['csv']['sha256'] for s in manifest['inputs'].values()}
    for key, pin in (pins | EXTRA).items():
        with require_file(root / key, pin).open() as f:
            for row in csv.DictReader(f):
                if 'parent' in row:
                    parents.add(row['parent'])
                if key.endswith('cart/index.csv'):
                    forms.add(row['reduced_formula'])
                old.add(row['reduced_formula'])
    return vocab, parents, forms, shapes, tags, old


def candidates(path, exclusions):
    vocab, parents, forms, shapes, tags, old = exclusions
    counts = Counter()
    pool = []
    for i, e in enumerate(entries(path, HULL)):
        parent, form, tag = identity(e)
        sites = e['structure']['sites']
        symbols = [s['species'][0]['element'] for s in sites]
        if parent in parents:
            counts['parent'] += 1
        elif form in forms:
            counts['formula'] += 1
        elif shape(form) in shapes:
            counts['protected_shape'] += 1
        elif tag in tags:
            counts['prototype'] += 1
        elif not vocab.issuperset(symbols) or len(sites) > 32:
            counts['outside_support'] += 1
        else:
            counts['eligible'] += 1
            rank = hashlib.sha256(f'hull50:{parent}'.encode()).digest()
            pool.append((rank, i, parent, form, tag, len(sites), form not in old))
    if sum(counts.values()) != 58546:
        raise ValueError('incomplete hull')
    return sorted(pool), counts


def quiet_atom(row):
    # Same strict boundary and operation order as --balance-low in loup_f_train.
    x, y, z = map(float, row.split()[4:7])
    return x*x + y*y + z*z < 0.25


def ordinary(root, ns, *, quiet=False):
    path = require_file(root / BASE / 'bp100/matpes.xyz', REPLAY)
    # Uniform hash ordering within atom count, one slot per old geometry.
    available = defaultdict(list)
    with path.open('rb') as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            n = int(line)
            header = f.readline()
            if quiet:
                if 2*sum(quiet_atom(next(f)) for _ in range(n)) < n:
                    continue
            else:
                for _ in range(n):
                    next(f)
            if n in ns:
                uid = re.search(rb' matpes_id=(\S+)', header)[1]
                salt = b'quiet50:' if quiet else b'replay50:'
                available[n].append((hashlib.sha256(salt + uid).digest(), pos))
    for group in available.values():
        group.sort(reverse=True)
    return path, available


def write_replay(old, offset, expected, control):
    old.seek(offset)
    n = int(old.readline())
    comment = old.readline().decode()
    uid = re.search(r' matpes_id=(\S+)', comment)[1]
    comment, removed = re.subn(r' energy=\S+', '', comment)
    if removed != 1 or ' stress=' not in comment or n != expected:
        raise ValueError('replay labels or size mismatch')
    control.write(f'{n}\n{comment}')
    for _ in range(n):
        control.write(next(old).decode())
    return uid


def quiet_control(root, stress, out):
    # Freeze the original filtered 50 GPa allocation, including its order.
    # Otherwise low-force replay would change which OTHER frames are drawn.
    with require_file(stress, STRESS).open('rb') as f:
        sizes = []
        for _ in range(SEATS):
            n = int(next(f))
            next(f)
            if 2*sum(quiet_atom(next(f)) for _ in range(n)) < n:
                raise ValueError('pressure example is ineligible for low-force replay')
            sizes.append(n)
        if f.read(1):
            raise ValueError('extra pressure records')
    path, available = ordinary(root, set(sizes), quiet=True)
    for n, count in Counter(sizes).items():
        if len(available[n]) < count:
            raise ValueError(f'not enough low-force {n}-atom frames')
    with path.open('rb') as old, out.open('x') as control:
        for n in sizes:
            write_replay(old, available[n].pop()[1], n, control)
    print(f'{len(sizes)} slots, {sum(sizes)} atoms, sha256={digest(out)}')


def encode(e):
    st = e['structure']
    cell = np.asarray(st['lattice']['matrix'])
    sites = st['sites']
    r = np.asarray([s['xyz'] for s in sites])
    forces = np.asarray([s['properties']['forces'] for s in sites])
    pressure = np.asarray(e['data']['stress'])
    if not (all(st['lattice']['pbc']) and np.isfinite(cell).all() and abs(np.linalg.det(cell)) > 1e-6
            and r.shape == forces.shape == (len(sites), 3) and np.isfinite(r).all() and np.isfinite(forces).all()
            and pressure.shape == (3, 3) and np.isfinite(pressure).all() and 490 < pressure.trace()/3 < 510):
        raise ValueError('invalid pressure geometry or labels')
    # ASE tension sign. Only the symmetric part couples to strain.
    sym = (pressure + pressure.T) * 0.5
    s6 = stress_kbar_to_ase(sym[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]])
    def vec(x):
        return ' '.join(repr(float(a)) for a in x)
    header = (f'{len(sites)}\nLattice="{vec(cell.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
              f'pbc="T T T" source=Alexandria_p050 mat_id={e["data"]["mat_id"]}')
    atoms = ''.join(f'{s["species"][0]["element"]} {vec(x)} {vec(y)}\n'
                    for s, x, y in zip(sites, r, forces, strict=True))
    return header, f' stress="{vec(s6)}"', atoms, pressure.trace()/30, np.linalg.norm(forces, axis=1).max()


def sample(root, index, hull, out):
    pool, counts = candidates(hull, restrictions(root, index))
    path, available = ordinary(root, {x[5] for x in pool})
    chosen = {}
    used, forms = set(), set()
    for _, i, parent, form, tag, n, new in pool:
        if not available[n] or parent in used or form in forms:
            continue
        used.add(parent)
        forms.add(form)
        chosen[i] = (available[n].pop()[1], new)
        if len(chosen) == SEATS:
            break
    if len(chosen) != SEATS:
        raise ValueError(f'not enough size-matched distinct formulas: {len(chosen)}')
    out.mkdir()
    with path.open('rb') as old, (out/'replay.xyz').open('x') as control, (out/'force.xyz').open('x') as force, \
            (out/'stress.xyz').open('x') as stress, (out/'slots.csv').open('x') as log:
        w = csv.writer(log, lineterminator='\n')
        w.writerow(['source_row', 'parent', 'formula', 'prototype', 'atoms', 'new_formula',
                    'replay_uid', 'pressure_GPa', 'max_force_eV_A'])
        for i, e in enumerate(entries(hull, HULL)):
            if i not in chosen:
                continue
            offset, new = chosen[i]
            n = len(e['structure']['sites'])
            uid = write_replay(old, offset, n, control)
            header, label, rows, p, f = encode(e)
            force.write(header + '\n' + rows)
            stress.write(header + label + '\n' + rows)
            w.writerow([i, *identity(e), n, int(new), uid, p, f])
    files = {f.name: digest(f) for f in out.iterdir()}
    record = {'hull': HULL, 'replay': REPLAY, 'veto': VETO, 'exclusions': counts, 'slots': len(chosen),
              'new_formulas': sum(new for _, new in chosen.values()), 'files': files}
    (out/'manifest.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(record)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='operation', required=True)
    a = sub.add_parser('veto', help='derive only identity exclusions from eight WBM archives')
    a.add_argument('wbm', type=Path)
    a.add_argument('index', type=Path)
    b = sub.add_parser('sample', help='match hull examples to frozen MatPES replay by site count')
    b.add_argument('root', type=Path)
    b.add_argument('index', type=Path)
    b.add_argument('hull', type=Path)
    b.add_argument('out', type=Path)
    c = sub.add_parser('quiet', help='match low-force eligibility as well as atom count for broad replay')
    c.add_argument('root', type=Path)
    c.add_argument('stress', type=Path, help='stress.xyz from the frozen sample')
    c.add_argument('out', type=Path)
    args = p.parse_args()
    if args.operation == 'veto':
        veto(args.wbm, args.index)
    elif args.operation == 'quiet':
        quiet_control(args.root, args.stress, args.out)
    else:
        sample(args.root, args.index, args.hull, args.out)


if __name__ == '__main__':
    main()
