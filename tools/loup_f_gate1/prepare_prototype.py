#!/usr/bin/env python3
"""Withhold two prototype cohorts without fitting, loading predictions or using test.

Python 3.10+, numpy, scipy, spglib 2.7.0, pyarrow, ase, lmdb. First run
prepare_frontier.py, prepare_prototype_parents.py and prepare the separate
fresh formula panels. Supply all three validation LMDBs in --omat-raw-dir.

  python prepare_prototype.py --matpes128k MAT --omat24-128k OMA \
      --frontier EXPANDED_AND_OLD_CHALLENGES --fresh FRESH_FORMULA_PANELS \
      --parents PARENT_LABELS.csv --added ADDED_TRAIN.xyz --raw-dir MATPES_PARQUET_DIR \
      --omat-raw-dir ORIGINAL_4096/omat24/raw --workers 12 --outdir NEW_DIRECTORY

Kaplan et al., https://arxiv.org/abs/2503.04070 (MatPES PBE v2025.3,
BSD-3-Clause). Barroso-Luque et al., https://arxiv.org/abs/2410.12771
§§2.2, 2.4 (OMat24, CC BY 4.0); corrected 241220 rattled-subsample validation.
No magnitude filters on E/F/S. The prototype definition is operational:
cross-tolerance orbit masks AND periodic distances (prepare_prototype_features).
OMat24 parent keys use metadata, not reconstructions of the unrattled lattice.
MatPES candidates are non-MD MP records; not all training parents have one.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import zlib

from ase.data import atomic_numbers, chemical_symbols
from ase.stress import voigt_6_to_full_3x3_stress
import lmdb
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
import spglib

import prepare_frontier as prior
import prepare_omat24 as omat
import prepare_prototype_features as features
import prepare_scale_data as matpes


OXIDES = [2727, 5306]  # Previous same-formula probes: frontier_oxides.csv


@dataclass
class Frame:
    uid: str
    parent: str
    species: list
    cell: np.ndarray
    pos: np.ndarray
    location: str = ''
    parent_orbits: str | None = None

    def geometry(self):
        return self.cell, self.pos, [atomic_numbers[s] for s in self.species]


def xyz(path):
    with path.open(encoding='ascii') as f:
        while line := f.readline():
            header = next(f)
            if ' sid=' in header:
                uid = re.search(r'\bsid=(\S+)', header)[1]
                parent = uid.split('_', 1)[0]
            else:
                uid = re.search(r'\bmatpes_id=(\S+)', header)[1]
                parent = re.search(r'\bmp_id=(\S+)', header)[1]
            cell = np.fromstring(re.search(r'Lattice="([^"]+)"', header)[1], sep=' ').reshape(3, 3)
            rows = [next(f).split(None, 4) for _ in range(int(line))]
            yield Frame(uid, parent, [r[0] for r in rows], cell, np.array([r[1:4] for r in rows], float))


def mat_record(r, offset):
    return Frame(r['matpes_id'], r['mp_id'], r['species'], np.asarray(r['lattice']).reshape(3, 3),
                 np.asarray(r['positions']), str(offset))


def mat_records(raw, old, ids, parents):
    """Include available non-MD proxies even when training used MD only."""
    candidates = []
    columns = ['matpes_id', 'mp_id', 'functional', 'species', 'pbc', 'provenance', 'positions', 'lattice']
    for split in prior.PARQUET:
        parquet = pq.ParquetFile(raw / f'{split}.parquet')
        pilot = prior.PILOT[split] + (OXIDES if split == 'validation' else [])
        for i, row in zip(pilot, parquet.read(columns=columns).take(pilot).to_pylist(), strict=True):
            old.append(mat_record(row, i))
            ids.add(row['matpes_id'])
            parents.add(row['mp_id'])
        start = 0
        for batch in parquet.iter_batches(columns=columns):
            mids = batch.column('matpes_id').to_pylist()
            mp = batch.column('mp_id').to_pylist()
            original = batch.column('provenance').field('original_mp_id').to_pylist()
            if original != mp:
                raise ValueError('MatPES parent ambiguity')
            indices = [i for i, uid in enumerate(mids) if uid == mp[i] and uid not in ids]
            for i, r in zip(indices, batch.take(indices).to_pylist(), strict=True):
                if r['provenance']['md_step'] is not None or not all(r['pbc']) or r['functional'] != 'PBE':
                    raise ValueError('Unexpected MatPES parent record')
                rec = mat_record(r, start + i)
                if rec.parent in parents:
                    old.append(rec)
                elif split == 'validation':
                    candidates.append(rec)
            start += batch.num_rows
    return candidates


def omat_records(raw, train_labels, old, ids, parents):
    """Resolve training + development/previous challenge parent metadata by SID."""
    with train_labels.open(encoding='ascii') as f:
        labels = {row['sid']: row['parent_prototype_label'] for row in csv.DictReader(f)}
    candidates = []
    for t in (300, 500, 1000):
        path = raw / f'val-{t}.aselmdb'
        with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
            for k, data in txn.cursor():
                if not k.isdigit():
                    continue
                r = json.loads(zlib.decompress(data))
                meta = r['data']
                uid = meta['sid']
                parent = meta['parent_id'].split('_', 1)[0]
                if (meta['calc_id'] != f'rattled-{t}-subsampled' or meta['task_type'] != 'Static'
                        or not uid.startswith(meta['parent_id'] + '_') or not re.fullmatch('agm[0-9]+', parent)):
                    raise ValueError(f'Unexpected OMat24 record {path}:{k}')
                label = meta['parent_prototype_label']
                if uid in ids:
                    labels[uid] = label
                elif parent not in parents and all(r['pbc']):
                    candidates.append(Frame(uid, parent, [chemical_symbols[z] for z in r['numbers']],
                                            np.asarray(r['cell']), np.asarray(r['positions']),
                                            f'{path.name}:{k.decode()}', features.parent_key(label)))
    for frame in old:
        if frame.parent.startswith('agm'):
            frame.parent_orbits = features.parent_key(labels.pop(frame.uid))
    if labels:
        raise ValueError('Training parent labels do not match split')
    return candidates


def census(args):
    old = list(xyz(args.frontier / 'train262144.xyz'))
    common = {s for f in old[:131072] for s in f.species}
    om = list(xyz(args.omat24_128k / 'train.xyz'))
    common &= {s for f in om for s in f.species}
    old.extend(om)
    for path in (args.matpes128k / 'valid512.xyz', args.omat24_128k / 'validation.xyz',
                 args.frontier / 'matpes_challenge.xyz', args.frontier / 'omat24_challenge.xyz',
                 args.fresh / 'matpes_fresh.xyz', args.fresh / 'omat24_fresh.xyz'):
        old.extend(xyz(path))
    ids = {f.uid for f in old}
    parents = {f.parent for f in old}
    mat = mat_records(args.raw_dir, old, ids, parents)
    omat_candidates = omat_records(args.omat_raw_dir, args.parents, old, ids, parents)
    by_parent = {f.parent: f.parent_orbits for f in om}
    for frame in xyz(args.added):
        frame.parent_orbits = by_parent[frame.parent]
        old.append(frame)
    return old, common, {'matpes': mat, 'omat24': omat_candidates}


def keys(frame, syms):
    # Origin conventions can permute Wyckoff letters (even after 8-decimal
    # serialization). Retain only the partition of orbits by equal letter,
    # deliberately merging more than just origin-equivalent prototypes.
    # Neither P1 nor inversion-only P-1 is evidence of a shared/novel prototype.
    result = set()
    for key in (*syms, frame.parent_orbits):
        if key:
            sg, letters = key.split(':')
            if int(sg) > 2:
                result.add((int(sg), tuple(sorted(Counter(letters).values()))))
    return result


def coarse(frame, orbits):
    stoich = features.composition(frame.species)
    return {(sg, stoich) for sg, _ in orbits}


def sid_family(f):
    return '_'.join(f.uid.split('_')[1:4]) if f.parent.startswith('agm') else None


def nearest(train, probes, workers):
    # Brute-force scan, no size/stoichiometry buckets or approximate neighbour index.
    def block(start):
        dist = cdist(probes[start:start + 16], train)
        return [(j, dist[i, j] / np.sqrt(train.shape[1])) for i, j in enumerate(dist.argmin(axis=1))]

    with ThreadPoolExecutor(min(workers, 8)) as executor:
        for rows in executor.map(block, range(0, len(probes), 16)):
            yield from rows


def select(args, out, old, common, candidates):
    pool = Pool(args.workers)
    profiles = np.empty((len(old), features.K * features.BINS))
    known, chemistry, families = set(), set(), set()
    counts = Counter(history=len(old), mp_parents=len({f.parent for f in old if f.parent.startswith('mp-')}),
                     mp_static=len({f.parent for f in old if f.parent == f.uid}),
                     omat_metadata=sum(bool(f.parent_orbits) for f in old),
                     omat_missing=sum(not f.parent_orbits and f.parent.startswith('agm') for f in old))
    with pool:
        for i, (syms, profile, _) in enumerate(pool.imap(features.fingerprint, (f.geometry() for f in old), 64)):
            frame = old[i]
            orbits = keys(frame, syms)
            counts['unresolved_symprec_calls'] += syms.count(None)
            known.update(orbits)
            chemistry.update(coarse(frame, orbits))
            if family := sid_family(frame):
                families.add(family)
            profiles[i] = profile
        counts['historical_orbit_keys'] = len(known)
        print('Exclusions:', counts, flush=True)
        probes = []
        for corpus, frames in candidates.items():
            counts[corpus + '_source_candidates'] = len(frames)
            for f in frames:
                n = len(f.species)
                if not 2 <= n <= 128 or not common.issuperset(f.species):
                    continue
                vol = abs(np.linalg.det(f.cell)) / n
                if not 3 <= vol <= 120 or np.linalg.norm(np.linalg.inv(f.cell), axis=0).max() > 1:
                    continue
                counts[corpus + '_geometry_vocab'] += 1
                if corpus == 'omat24':
                    parent_keys = keys(f, ())
                    if not parent_keys or parent_keys & known or sid_family(f) in families:
                        continue
                probes.append((corpus, f))
        eligible = []
        stream = pool.imap(features.fingerprint, (f.geometry() for _, f in probes), 32)
        for (corpus, f), (syms, profile, d) in zip(probes, stream, strict=True):
            if d < 0.75 or None in syms:
                continue
            if corpus == 'matpes' and any(int(k.split(':')[0]) <= 2 for k in syms):
                continue
            orbits = keys(f, syms)
            if orbits & known:
                continue
            counts[corpus + '_novel_orbits'] += 1
            eligible.append((corpus, f, syms, profile, d))
    eligible.sort(key=lambda t: hashlib.sha256(('loup-f-prototype-v1:' + t[1].uid).encode()).digest())
    chosen = {'matpes': [], 'omat24': []}
    selected = np.empty((len(eligible), profiles.shape[1]))
    selected_parents = set()
    rows = []
    for (corpus, f, syms, profile, d), (j, distance) in zip(
            eligible, nearest(profiles, np.array([t[3] for t in eligible]), args.workers), strict=True):
        if distance <= 0.02:
            continue
        counts[corpus + '_above_002'] += 1
        counts[corpus + '_above_003'] += int(distance > 0.03)
        orbits = keys(f, syms)
        if f.parent in selected_parents or orbits & known or sid_family(f) in families:
            continue
        if rows and cdist(profile[None], selected[:len(rows)]).min() / np.sqrt(profile.size) <= 0.02:
            continue
        cell, pos, z = f.geometry()
        wrapped = matpes.wrap_positions(pos, cell)
        if corpus == 'matpes':
            wrapped = np.asarray([[float(f'{x:.8f}') for x in row] for row in wrapped])
        serialized, _, _ = features.fingerprint((cell, wrapped, z))
        if None in serialized or keys(f, serialized) != orbits:
            counts[corpus + '_unstable_serialization'] += 1
            continue
        known.update(orbits)
        if family := sid_family(f):
            families.add(family)
        selected[len(rows)] = profile
        selected_parents.add(f.parent)
        # Additional sensitivity stratum against historical data, not a second selection.
        unseen = not (coarse(f, orbits) & chemistry)
        rows.append(dict(corpus=corpus, frame=len(chosen[corpus]), source=f.location, uid=f.uid, parent=f.parent,
                         atoms=len(f.species), min_distance_A=f'{d:.7f}', sym_003=syms[0], sym_015=syms[1],
                         parent_orbits=f.parent_orbits, nearest_uid=old[j].uid, profile_rms=f'{distance:.9f}',
                         unseen_sg_stoich=int(unseen), strict=int(distance > 0.03 and unseen),
                         profile_sha256=hashlib.sha256(np.rint(profile * 1e8).astype('<i8')).hexdigest()))
        chosen[corpus].append(f)
        counts[corpus + '_accepted'] += 1
    if not all(chosen.values()):
        raise ValueError(f'Empty panel: {counts}')
    with (out / 'records.csv').open('w', encoding='ascii', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: (x['corpus'], x['frame'])))
    return chosen, counts


def serialize(args, out, chosen):
    # Retrieve the original labels only after geometry-only selection is final.
    indices = [int(f.location) for f in chosen['matpes']]
    table = pq.ParquetFile(args.raw_dir / 'validation.parquet').read(columns=matpes.COLS)
    with (out / 'matpes_prototype.xyz').open('w', encoding='ascii', newline='\n') as stream:
        for r in table.take(indices).to_pylist():
            r['positions'] = matpes.wrap_positions(r['positions'], r['lattice']).tolist()
            stream.write(matpes.row_to_extxyz(r, 'prototype'))
    with (out / 'omat24_prototype.xyz').open('w', encoding='ascii', newline='\n') as stream, ExitStack() as stack:
        txns = {}
        for f in chosen['omat24']:
            name, key = f.location.split(':')
            if name not in txns:
                env = stack.enter_context(lmdb.open(str(args.omat_raw_dir / name), readonly=True,
                                                    lock=False, subdir=False))
                txns[name] = stack.enter_context(env.begin())
            r = json.loads(zlib.decompress(txns[name].get(key.encode())))
            tensor = voigt_6_to_full_3x3_stress(r['stress'])
            pos = matpes.wrap_positions(f.pos, f.cell)
            stream.write(f'{len(pos)}\nLattice="{omat.numbers(f.cell.flat)}" '
                         f'Properties=species:S:1:pos:R:3:forces:R:3 energy={r["energy"]!r} '
                         f'stress="{omat.numbers(tensor.flat)}" pbc="T T T" source=dft sid={f.uid} split=prototype\n')
            for s, x, force in zip(f.species, pos, r['forces'], strict=True):
                stream.write(f'{s} {omat.numbers(x)} {omat.numbers(force)}\n')


def prepare(args, out):
    inputs = {args.matpes128k / 'train131072.xyz': prior.BASE['train131072.xyz'],
              args.matpes128k / 'valid512.xyz': prior.BASE['valid512.xyz'],
              args.omat24_128k / 'train.xyz': prior.BASE['train.xyz'],
              args.omat24_128k / 'validation.xyz': prior.BASE['validation.xyz'],
              args.added: '968c918a0b0faa9dbe0dabfef0c1a1293ee3348c868243d184a83cc36b13cceb',
              args.parents: '04a8fcaa132689cb0ad01df1c8f3dea4d101e6350e03c97e71721d2368995440',
              args.fresh / 'matpes_fresh.xyz': '69be39023b799e312c14347cb053934114af92ddbec02061a92db668df7eec7e',
              args.fresh / 'omat24_fresh.xyz': 'ba1ad00a74c06f204f18facc1433aa722e4a1d0c7f914c7d8a91c23e25db5b25'}
    inputs.update({args.frontier / name: sha for name, sha in prior.OUTPUT.items()})
    inputs.update({args.raw_dir / f'{split}.parquet': sha for split, sha in prior.PARQUET.items()})
    inputs.update({args.omat_raw_dir / f'val-{t}.aselmdb': omat.SHARDS['val', t]['data'] for t in (300, 500, 1000)})
    for path, digest in inputs.items():
        prior.require_hash(path, digest)
    chosen, counts = select(args, out, *census(args))
    serialize(args, out, chosen)
    report = dict(inputs={path.name: sha for path, sha in inputs.items()}, counts=counts,
                  outputs={path.name: omat.sha256(path) for path in sorted(out.iterdir())},
                  numpy=np.__version__, spglib=spglib.__version__)
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ('matpes128k', 'omat24-128k', 'frontier', 'fresh', 'parents', 'added', 'raw-dir', 'omat-raw-dir', 'outdir'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    out = args.outdir.resolve()
    if out.exists() or out.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error('Use a new directory outside the repository')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        prepare(args, Path(tmp))
        Path(tmp).rename(out)
