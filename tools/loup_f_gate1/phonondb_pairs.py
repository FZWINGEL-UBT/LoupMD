#!/usr/bin/env python3
"""Extract antipodal PBEsol displacements for a curvature-transfer experiment.

Atsushi Togo's PhononDB (2018-04-17), CC BY 4.0, mirrored by WMD-group:
https://github.com/WMD-group/phononDB/tree/b5fa78d25c2d983d8fdfaf4ce063d713a529bfc2
https://github.com/atztogo/phonondb (functional). No interpolated forces,
no fake zero-force reference and no mixing of PBEsol energies with PBE.

Run against the frozen bp100/random cache. One crystal per reduced formula.
DEV is disjoint from this curvature pool, NOT necessarily from pretraining.
"""

import argparse
import csv
import hashlib
import io
import json
import lzma
import math
import re
import tarfile
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

REV = 'b5fa78d25c2d983d8fdfaf4ce063d713a529bfc2'
SOURCE = f'https://codeload.github.com/WMD-group/phononDB/tar.gz/{REV}'
ARCHIVE = 'a02a88d9837094fc32cfbb8a5e2d2f95b66eda21074c24b82c052b5bcf5124a3'
LOCK = '314f7618e3fbfe1a258f51248100fde1e47754c90cb157d48618421624e99313'
BASE = 'loup-f2-data/independent/purge/release/'
PINS = {
    BASE + 'manifest.json': '4d601e51eb159871a4d0605ad0730c6ef51428180a73cacc31749a174c03ef7e',
    BASE + 'bp100/certified.csv': '2ba36633e06366f5a63e1acf4c16ba56b92788b74a5e25625564223dfcc3ac3e',
    'loup-f2-data/independent/locked/records.csv': '83646c98683ff74317a87433023246dd411358dab170ad4bfcdbd8c1e7ab6930',
    'loup-f-long120/panel/reserved.csv': '4051945d66575ba2698485941245041b3712f5cd2e94922ab599075984998caf',
    'loup-f-large/matpes128k/valid512.xyz': '07909f99c012562e47584e18857595dc366fbfcef75d4a69e49bb97882f917c2',
    'loup-f-large/omat24_128k/validation.xyz': '66404231232ca6c130a4592bf322c2369ca2c9d5e9f1da52b88f51263ff474a4',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def formula(species):
    n = Counter(species)
    d = math.gcd(*n.values())
    return ''.join(f'{s}{n[s]//d}' for s in sorted(n))


def shape(form):
    return tuple(sorted(map(int, re.findall('[0-9]+', form))))


def boundary(root):
    # Block the three independent phonon diagnostics and all six trajectory
    # probes by chemistry too, even if a different polymorph is available.
    forms = {'Si1', 'O2Si1', 'O3Sr1Ti1', 'O1Si3', 'Ag2Ba2In1', 'Cd1Se3',
             'As1Cl6Na3', 'Dy2Pm1Y7', 'Cl6Gd1Na1Rb2'}
    parents, shapes = {'mp-149', 'mp-5229', 'mp-639741'}, set()
    for key, pin in PINS.items():
        path = root/key
        if digest(path) != pin:
            raise ValueError(f'wrong input: {key}')
        with path.open() as f:
            if key.endswith('.json'):
                vocab = set(json.load(f)['vocabulary'])
            elif key.endswith('.csv'):
                for row in csv.DictReader(f):
                    parents.add(row['parent'])
                    forms.add(row['reduced_formula'])
                    if key.endswith('certified.csv'):
                        # No AFLOW labels here. Protect every anonymous shape
                        # that could re-introduce one of the purged prototypes.
                        shapes.add(shape(row['reduced_formula']))
            else:
                for line in f:
                    header = next(f)
                    pid = re.search(r' (?:mp_id|sid)=([^_ ]+)', header)[1]
                    parents.add(pid)
                    forms.add(formula(next(f).split()[0] for _ in range(int(line))))
    return vocab, parents, forms, shapes


def members(source):
    seen = set()
    with tarfile.open(source, 'r|gz') as archive:
        for item in archive:
            if not item.name.endswith('.tar.lzma'):
                continue
            match = re.fullmatch(r'phononDB-' + REV + r'/phonon_db_tarred/materials-id-(\d+)-.*\.tar\.lzma', item.name)
            if not match or not item.isfile() or item.name in seen:
                raise ValueError(item.name)
            seen.add(item.name)
            yield int(match[1]), archive.extractfile(item).read()


def read_member(archive, name):
    items = [i for i in archive if i.name.split('/')[-1] == name]
    if len(items) != 1 or not items[0].isfile():
        raise ValueError(name)
    return archive.extractfile(items[0]).read()


def pairs(records):
    # Pair only equal and opposite displacements at the *same* site.
    table = {}
    for i, row in enumerate(records):
        u = np.asarray(row['displacement'], float)
        if u.shape != (3,) or not abs(np.linalg.norm(u)-.01) < 1e-10:
            raise ValueError('not a 0.01 A displacement')
        key = (row['atom'], tuple(u.round(11)))
        if key in table:
            raise ValueError('duplicate displacement')
        table[key] = i
    return [(i, table[opp]) for (site, v), i in table.items()
            if (opp := (site, tuple(-x for x in v))) in table and i < table[opp]]


def crystal(blob):
    # Decompress once: INCAR, displacement metadata and forces are not
    # stored in request order. Never unpack paths onto the filesystem.
    return tarfile.open(fileobj=io.BytesIO(lzma.decompress(blob)), mode='r:')


def geometry(ar):
    spec = yaml.load(read_member(ar, 'disp.yaml'), Loader=yaml.CSafeLoader)
    # Both schema generations store fractional positions in FORCE_SETS order.
    atoms, key = (spec['points'], 'coordinates') if 'points' in spec else (spec['atoms'], 'position')
    symbols = [r['symbol'] for r in atoms]
    cell = np.asarray(spec['lattice'], float)
    coords = np.asarray([r[key] for r in atoms], float) @ cell
    if (coords.shape != (spec['natom'], 3) or not np.isfinite(coords).all()
            or not abs(np.linalg.det(cell)) > 1e-8):
        raise ValueError('invalid PhononDB geometry')
    return symbols, cell, coords, spec['displacements']


def inspect(item):
    mp, blob = item
    with crystal(blob) as ar:
        if not re.search(rb'^\s*GGA\s*=\s*PS\s*$', read_member(ar, 'INCAR-force'), re.MULTILINE):
            return 'other_functional'
        syms, _, _, records = geometry(ar)
        if not vocabulary.issuperset(syms):
            return 'vocabulary'
        parent, form = f'mp-{mp}', formula(syms)
        if parent in blocked_parents or form in blocked_forms:
            return 'prior_evaluation'
        if shape(form) in blocked_shapes:
            return 'reserved_shape'
        ab = pairs(records)
        if not ab:
            return 'one_sided'
        rank = hashlib.sha256(f'phonondb-20180417:{mp}'.encode()).hexdigest()
        return {'parent': parent, 'reduced_formula': form, 'sites': len(syms), 'pairs': len(ab),
                'rank': rank, 'sha256': hashlib.sha256(blob).hexdigest()}


def lock(source, root, output):
    global vocabulary, blocked_parents, blocked_forms, blocked_shapes
    if digest(source) != ARCHIVE:
        raise ValueError('wrong PhononDB snapshot')
    vocabulary, blocked_parents, blocked_forms, blocked_shapes = boundary(root)
    counts, records = Counter(), []
    with get_context('fork').Pool(6) as pool:
        for result in pool.imap(inspect, members(source), chunksize=16):
            if isinstance(result, str):
                counts[result] += 1
            else:
                records.append(result)
    # Neither the rank nor any eligibility decision depends on DFT forces.
    rows, seen = [], set()
    for row in sorted(records, key=lambda x: x['rank']):
        form = row['reduced_formula']
        if form in seen:
            counts['same_formula'] += 1
            continue
        seen.add(form)
        row['split'] = 'dev' if len(rows) < 256 else 'train'
        counts[row['split']] += 1
        rows.append(row)
    if not counts['train'] or len({r['parent'] for r in rows}) != len(rows):
        raise ValueError('empty training set or duplicate MP ID')
    output.mkdir()
    path = output/'pairs.csv'
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    meta = {'source': SOURCE, 'archive': ARCHIVE, 'pins': PINS, 'counts': counts, 'lock': digest(path)}
    for split in ('train', 'dev'):
        group = [r for r in rows if r['split'] == split]
        meta[split] = {'pairs': sum(r['pairs'] for r in group), 'sites': sum(r['sites']*r['pairs'] for r in group)}
    (output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(counts, meta['train'], meta['dev'], meta['lock'])


def sample(item):
    mp, blob, row = item
    if hashlib.sha256(blob).hexdigest() != row['sha256']:
        raise ValueError(f'mp-{mp}: changed member')
    with crystal(blob) as ar:
        syms, cell, xyz, records = geometry(ar)
        values = read_member(ar, 'FORCE_SETS').split()
    n = len(syms)
    if (formula(syms) != row['reduced_formula'] or [int(values[0]), int(values[1])] != [n, len(records)]
            or len(values) != 2 + len(records)*(4+3*n)):
        raise ValueError(f'mp-{mp}: inconsistent FORCE_SETS')
    offsets = pairs(records)
    # One equal-budget direction per crystal; do not overweight low symmetry.
    a, b = offsets[int(row['rank'], 16) % len(offsets)]
    frames = []
    lattice = ' '.join(map(str, cell.ravel()))
    for index in (a, b):
        start = 2 + index*(4+3*n)
        atom = int(values[start])-1
        disp = np.asarray(values[start+1:start+4], float)
        f = np.asarray(values[start+4:start+4+3*n], float).reshape(n, 3)
        if (not 0 <= atom < n or atom+1 != records[index]['atom']
                or not np.allclose(disp, records[index]['displacement'], rtol=0, atol=1e-10)
                or not np.isfinite(f).all()):
            raise ValueError(f'mp-{mp}: missing or misordered force block {index}')
        coords = xyz.copy()
        coords[atom] += disp
        if index == a:
            direction = disp
        elif not np.allclose(direction, -disp, rtol=0, atol=1e-10):
            raise ValueError(f'mp-{mp}: inconsistent pair')
        lines = [str(n), f'Lattice="{lattice}" Properties=species:S:1:pos:R:3:forces:R:3 pbc="T T T" '
                 f'source=dft functional=PBEsol mp_id=mp-{mp} disp_index={index}']
        lines.extend(s+' '+' '.join(map(str, (*x, *force))) for s, x, force in zip(syms, coords, f))
        frames.append('\n'.join(lines)+'\n')
    return row['split'], ''.join(frames), [row['parent'], row['reduced_formula'], n, a, b, atom, *direction]


def release(source, locked, output):
    if digest(locked/'pairs.csv') != LOCK or digest(source) != ARCHIVE:
        raise ValueError('changed lock or snapshot')
    with (locked/'pairs.csv').open() as f:
        rows = {r['parent']: r for r in csv.DictReader(f)}
    output.mkdir()
    with (output/'train.xyz').open('x') as train, (output/'dev.xyz').open('x') as dev, \
            (output/'index.csv').open('x', newline='') as index, get_context('fork').Pool(6) as pool:
        files = {'train': train, 'dev': dev}
        table = csv.writer(index, lineterminator='\n')
        table.writerow('split first_frame parent reduced_formula sites a b atom dx dy dz'.split())
        start = Counter()
        tasks = ((mp, blob, rows[f'mp-{mp}']) for mp, blob in members(source) if f'mp-{mp}' in rows)
        seen = set()
        for split, frames, meta in pool.imap(sample, tasks, chunksize=8):
            if meta[0] in seen:
                raise ValueError('duplicate direction source')
            seen.add(meta[0])
            files[split].write(frames)
            table.writerow([split, start[split], *meta])
            start[split] += 2
    if seen != rows.keys():
        raise ValueError('missing direction source')
    pins = {k: digest(output/k) for k in ('dev.xyz', 'train.xyz', 'index.csv')}
    meta = {'lock': LOCK, 'sha256': pins, 'frames': start, 'functional': 'PBEsol'}
    (output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('root', type=Path, help='workspace for identity lock; locked directory for --release')
    cli.add_argument('output', type=Path)
    cli.add_argument('--release', action='store_true', help='write one antipodal pair per locked formula')
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp)/'staged'
        (release if args.release else lock)(args.source, args.root, path)
        path.rename(args.output)


if __name__ == '__main__':
    main()
