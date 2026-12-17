#!/usr/bin/env python3
"""Matched OMat24 trajectory TRAIN appends (Linux CPU; prepare_million.py stack).

Barroso-Luque et al., arXiv:2410.12771, CC BY 4.0, official 251210 1M
random subsplit. In a fresh RAW directory, stream only these TRAIN members:

  set -euo pipefail
  curl -fsS https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/251210/omat24_1M_251210.tar.gz | \
    tar -xzf - --no-same-owner --no-same-permissions ./train/{aimd-from-PBE-{1000,3000}-{npt,nvt},rattled-relax}/train.aselmdb

  python prepare_diverse.py --cache-root CACHE --million MILLION --targeted EXTRA \
    --radial RADIAL --raw RAW --count 65536 --outdir FRESH

Use trusted complete MILLION (including tmp/), EXTRA and RADIAL from the
preceding recipes. Append exactly ONE of FRESH/{random,stratified}/omat24.xyz
AFTER those three OMat24 blocks. The two arms intentionally share some frames.
The control is random among eligible new formulas, not raw MD timesteps.
"""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations_with_replacement
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import prepare_million as baseline

URL = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/251210/omat24_1M_251210.tar.gz'
ARCHIVE_SHA256 = '789ecc1306575a1652806b339265d7659c57282eeb1b3e3b54ba0e1154938b81'
RADIAL_SHA256 = '965727480ec56b74ab785f54897cae7d9b979508954f9dfd4d8db2e50cb4a43a'
# Literal 1-based LMDB keys. No validation, test, or static rattle source.
SOURCES = {
    'aimd-from-PBE-1000-npt': (211578, 'ec55a38013eb2e7a60c3bed4a375e25e797730aa96ed5e7f00eef67c54f6e80b'),
    'aimd-from-PBE-1000-nvt': (201512, 'acac5dae2b147f1193a0cfe0e32510272ade131c48ce7b9e45103babbaaa7bae'),
    'aimd-from-PBE-3000-npt': (60477, 'f9c9c2b8cf156192dd1a40e6cf2ccdf67c1b88ce410a29bfebee84640da68e68'),
    'aimd-from-PBE-3000-nvt': (78011, 'c5b315b3170eee4e22e4748ab64ba6989cb220a731710f102baa7c2f9e6f77be'),
    'rattled-relax': (100543, 'd7be82771964f04109b97619ff6d7010c79ce7b2c55b69c298b73eba4ed7e138'),
}
SEED = 'loup-f-diverse-v1'


class Sample(NamedTuple):
    source: str
    key: int
    parent: str
    formula: str
    family: str
    sites: int
    peak: float
    endpoints: int
    pairs: tuple

    @property
    def block(self):
        return self.source, self.sites


def member(source):
    return f'train/{source}/train.aselmdb'


def init_contacts(old, work):
    global vocab
    # Same frozen support and exact periodic endpoint test as prepare_targeted.
    # Only use the TRAIN prefix and vocabulary from the trusted million recipe.
    base, _, _, vocab = scan.load_pickle(old/'tmp/boundary.pkl')
    assert len(vocab) == 83 and len(base[1]) == 135636
    scan.support = np.zeros(10000, np.int32)
    for *_, z in base[1][:131072]:
        for a, b in combinations_with_replacement(sorted(set(z)), 2):
            scan.support[100*a+b] += 1
    scan.rare = (scan.support < 100).astype(np.uint8)
    lib = work/'contacts.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared',
                    Path(__file__).with_name('targeted_contacts.cpp'), '-o', lib], check=True)
    scan.test = ct.CDLL(str(lib)).contacts
    scan.test.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p]*7
    scan.test.restype = ct.c_int
    # Match the C++ contacts() bound, including 72–96 atom AIMD cells.
    scan.pairs = (ct.c_int * (120*119//2))()
    scan.counts = (ct.c_int * 3)()


def freeze(root, old, extra, radial):
    global parents, formulas, veto
    pins = json.loads(baseline.load('radial_data_audit.json', RADIAL_SHA256))
    targeted = json.loads(baseline.load(pins['prefix_manifest'], pins['prefix_sha256']))
    sources = json.loads(baseline.load(pins['source_manifest'], pins['source_sha256']))
    parents, formulas, veto = set(), set(), set()
    for directory, tag, manifest, heads in ((old, 'prefix', targeted, boundary.heads),
                                            (extra, 'extra', targeted, boundary.heads),
                                            (radial, 'extra', pins, ('omat24',))):
        for head in heads:
            for ext in ('csv', 'xyz'):
                baseline.require_hash(directory/f'{head}.{ext}', manifest[head][f'{tag}_{ext}_sha256'])
            with (directory/f'{head}.csv').open() as fp:
                for r in csv.DictReader(fp):
                    parents.add(r['parent'])
                    formulas.add(r['reduced_formula'])
                    veto.add(bytes.fromhex(r['raw_mic_sha256']))
    assert len(veto) == pins['total_frames'] == 1212416
    audit = dict(prefix_frames=len(veto), prefix_parents=len(parents), prefix_formulas=len(formulas),
                 prefix_manifest='radial_data_audit.json', prefix_sha256=RADIAL_SHA256)
    # Only identity, species and geometry enter from evaluation. Block ALL
    # evaluation formulas, even those already shared with older training data.
    held = 0
    for paths in boundary.evals.values():
        for path in paths:
            baseline.require_hash(path, sources['inputs'][str(path.relative_to(root))])
            for n, h, lines in boundary.frames(path):
                _, parent = boundary.identity(h)
                parents.add(parent)
                fields = [line.split(None, 4) for line in lines]
                z = bytes(boundary.Z[a[0].decode()] for a in fields)
                assert len(z) == int(n) and b'pbc="T T T"' in h
                formulas.add(boundary.formula(bytes(sorted(z))))
                cell = np.fromstring(h.split(b'Lattice="')[1].split(b'"')[0], sep=' ').reshape(3, 3)
                pos = np.array([a[1:4] for a in fields], float)
                veto.update(prep.geometry(z, cell, pos)[0])
                held += 1
    assert held == pins['frozen_evaluation_frames'] == 23885
    audit['frozen_evaluation_frames'] = held
    return audit


def array(r, name, shape, dtype='float64'):
    # 251210 encodes ASE arrays, whereas 241018 stored ordinary JSON lists.
    dims, kind, values = r[name]['__ndarray__']
    assert dims == shape and kind == dtype
    return values


def unpack(r, n):
    cell = np.array(array(r, 'cell', [3, 3]), float).reshape(3, 3)
    pos = np.array(array(r, 'positions', [n, 3]), float).reshape(n, 3)
    r['forces'] = np.array(array(r, 'forces', [n, 3]), float).reshape(n, 3)
    r['stress'] = array(r, 'stress', [6])
    return cell, pos


def identify(source, d):
    assert d['calc_id'] == source
    task = 'Structure Optimization' if source == 'rattled-relax' else 'Molecular Dynamics'
    if d['task_type'] != task:
        return None  # The upstream AIMD shards also contain static snapshots.
    sid, pid = d['sid'], d['parent_id']
    parent = pid.split('_', 1)[0]
    trajectory, step = sid.rsplit('_', 1)
    assert re.fullmatch('agm[0-9]+', parent) and trajectory.startswith(pid+'_')
    assert f'_{source}_' in trajectory and step.isdecimal()
    return parent, trajectory, int(step)


def eligible(source, key, r):
    info = r['data']
    identity = identify(source, info)
    if identity is None:
        return 'other_task'
    parent = identity[0]
    # The AGM parent is the leading component of every SID/trajectory ID.
    if parent in parents:
        return 'blocked_parent'
    if not info.get('parent_prototype_label'):
        return 'no_prototype'
    n, = r['numbers']['__ndarray__'][0]
    if not 2 <= n <= 64:
        return 'size'
    z = bytes(array(r, 'numbers', [n], 'int64'))
    if not vocab.issuperset(z):
        return 'vocabulary'
    form = boundary.formula(bytes(sorted(z)))
    if form in formulas:
        return 'blocked_formula'
    cell, pos = unpack(r, n)
    f, s, e = r['forces'], r['stress'], r['energy']
    if array(r, 'pbc', [3], 'bool') != [True]*3 or not all(np.isfinite(a).all() for a in (cell, pos, f, s, e)):
        return 'nonfinite_pbc'
    peak = float(np.linalg.norm(f, axis=1).max())
    if not -30 <= e/n <= 5 or peak > 50 or np.abs(s).max() > 2:
        return 'labels'
    if not 3*n <= abs(np.linalg.det(cell)) <= 120*n or np.linalg.norm(np.linalg.inv(cell), axis=0).max() > 1:
        return 'cell'
    hashes, d, _, _, _, wrapped = prep.geometry(z, cell, pos)
    if d < .75 or not veto.isdisjoint(hashes):
        return 'distance_or_duplicate'
    _, _, sites, codes = scan.contacts(z, cell, wrapped, f)
    family = info['parent_prototype_label'].split(':')[0]
    return Sample(source, key, parent, form, family, n, peak, sites, codes)


def database(source):
    return scan.lmdb.open(str(raw/member(source)), readonly=True, lock=False, subdir=False)


def candidates(task):
    source, start, stop = task
    rows, counts = [], Counter()
    with database(source) as env, env.begin() as txn:
        for key in range(start, stop):
            row = eligible(source, key, scan.read(txn.get(str(key).encode())))
            if isinstance(row, str):
                counts[row] += 1
            else:
                counts['eligible'] += 1
                rows.append(row)
    return rows, counts


def census(audit):
    jobs = []
    stats = {}
    for source, (n, digest) in SOURCES.items():
        baseline.require_hash(raw/member(source), digest)
        stats[source] = Counter()
        for start in range(1, n+1, 4096):
            jobs.append((source, start, min(n+1, start+4096)))
    rows = []
    with get_context('fork').Pool(12) as pool:
        for (source, _, _), (batch, counts) in zip(jobs, pool.imap(candidates, jobs), strict=True):
            rows.extend(batch)
            stats[source].update(counts)
    for source, counts in stats.items():
        assert sum(counts.values()) == SOURCES[source][0]
    audit['screen'] = stats
    print('TRAIN screen', stats, flush=True)
    return rows


def draw(rows, count, audit):
    # Pick one random eligible frame per new reduced formula and AGM parent
    # globally, not separately per ensemble, shard, temperature or MD step.
    rng = random.Random(SEED)
    rng.shuffle(rows)
    pool, seen_p, seen_f = [], set(), set()
    for r in rows:
        if r.parent not in seen_p and r.formula not in seen_f:
            seen_p.add(r.parent)
            seen_f.add(r.formula)
            pool.append(r)
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} independent TRAIN candidates for {count} requested')
    rng.shuffle(pool)
    control = pool[:count]
    quota = Counter(r.block for r in control)
    # Prefer repeated rare/high contacts across distinct prototype families.
    # Then spread the remaining budget over families within each size/source.
    # Randomized input breaks all ties without favoring early trajectory steps.
    families, pairs, order = Counter(), defaultdict(set), []
    available = Counter()
    for r in pool:
        if r.pairs:
            rank = min((0, r.family in pairs[p], len(pairs[p]), -min(r.endpoints, 3)) for p in r.pairs)
            for pair in r.pairs:
                pairs[pair].add(r.family)
                available[pair] += 1
        else:
            family = r.block, r.family
            rank = (1, families[family])
            families[family] += 1
        order.append((rank, r))
    blocks = defaultdict(list)
    for _, r in sorted(order, key=lambda t: t[0]):
        if quota[r.block]:
            blocks[r.block].append(r)
            quota[r.block] -= 1
    assert not any(quota.values())
    # Same (source, atom count) at every index, not just matched totals.
    for group in blocks.values():
        rng.shuffle(group)
    stratified = [blocks[r.block].pop() for r in control]
    audit.update(independent_pool=len(pool), independent_rare_high_frames=sum(bool(r.pairs) for r in pool),
                 independent_rare_pair_types=len(available),
                 shared_frames=len(set(control).intersection(stratified)), matched_source_size_slots=count)
    return control, stratified, {p: (n, len(pairs[p])) for p, n in available.items()}


def emit(out, rows, transactions, available):
    out.mkdir()
    xyz, ledger = out/'omat24.xyz', out/'omat24.csv'
    with xyz.open('wb') as stream, ledger.open('w', newline='') as fp:
        wr = csv.writer(fp, lineterminator='\n')
        wr.writerow('frame shard key uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom reciprocal_max raw_mic_sha256 frame_sha256 trajectory step task_type rare_high_endpoints rare_pairs'.split())
        for i, row in enumerate(rows):
            source, key = row.source, row.key
            r = scan.read(transactions[source].get(str(key).encode()))
            info = r['data']
            parent, trajectory, step = identify(source, info)
            z = bytes(array(r, 'numbers', [row.sites], 'int64'))
            c, p = unpack(r, row.sites)
            hashes, d, _, v, recip, wrapped = prep.geometry(z, c, p)
            text = prep.serialize(False, r, z, c, wrapped, info['sid'], row.peak)
            temp = '' if source == 'rattled-relax' else source.split('-')[-2]
            wr.writerow([i, member(source), key, info['sid'], parent, row.formula, info['parent_prototype_label'],
                         temp, row.sites, row.peak, d, v, recip, hashes[0].hex(), hashlib.sha256(text).hexdigest(),
                         trajectory, step, info['task_type'], row.endpoints, ' '.join(map(str, row.pairs))])
            stream.write(text)
    return verify(xyz, ledger, rows, transactions, available)


def verify(xyz, ledger, rows, transactions, available):
    # Rejoin serialized frames and ledger to literal TRAIN keys, never corrected energy.
    seen, trajectories, counts, peaks = set(), set(), Counter(), Counter()
    families, pair_frames = defaultdict(set), Counter()
    endpoints = atoms = 0
    with ledger.open() as fp:
        for i, (row, rec, frame) in enumerate(zip(rows, csv.DictReader(fp), boundary.frames(xyz), strict=True)):
            assert rec['shard'] == member(row.source) and int(rec['key']) == row.key and int(rec['frame']) == i
            assert hashlib.sha256(frame[0]+frame[1]+b''.join(frame[2])).hexdigest() == rec['frame_sha256']
            r = scan.read(transactions[row.source].get(rec['key'].encode()))
            info = r['data']
            parent, traj, step = identify(row.source, info)
            assert boundary.identity(frame[1]) == (info['sid'], parent) == (rec['uid'], rec['parent'])
            assert rec['trajectory'] == traj and int(rec['step']) == step and traj not in trajectories
            assert rec['family'] == info['parent_prototype_label'] and rec['task_type'] == info['task_type']
            trajectories.add(traj)
            z, cell, pos, f, e, s = prep.decode(frame)
            n = len(z)
            assert n == row.sites == int(rec['sites']) and z == bytes(array(r, 'numbers', [n], 'int64'))
            assert parent == row.parent and parent not in parents and row.formula not in formulas
            assert boundary.formula(bytes(sorted(z))) == rec['reduced_formula'] == row.formula
            c, p = unpack(r, n)
            assert np.array_equal(c, cell) and np.array_equal(f, r['forces']) and e == r['energy']
            assert array(r, 'pbc', [3], 'bool') == [True]*3 and b'source=dft sid=' in frame[1]
            peak = float(np.linalg.norm(f, axis=1).max())
            assert peak == row.peak == float(rec['peak_eVA']) and peak <= 50
            weight = min(1., (35/peak)**1.5) if peak else 1.
            assert float(frame[1].split(b' weight=')[1]) == float(f'{weight:.9g}')
            xx, yy, zz, yz, xz, xy = r['stress']
            assert np.array_equal(s, [xx, xy, xz, xy, yy, yz, xz, yz, zz])
            shift = (pos-p) @ np.linalg.inv(cell)
            assert np.abs((shift-np.rint(shift)) @ cell).max() < 1e-10
            raw_hashes, d, _, volume, reciprocal, _ = prep.geometry(z, c, p)
            printed, d2, *_ = prep.geometry(z, cell, pos)
            assert raw_hashes[0].hex() == rec['raw_mic_sha256'] and min(d, d2) >= .75
            assert 3 <= volume <= 120 and reciprocal <= 1
            hashes = raw_hashes+printed
            assert seen.isdisjoint(hashes) and veto.isdisjoint(hashes)
            seen.update(hashes)
            _, _, sites, codes = scan.contacts(z, cell, pos, f)
            assert (sites, codes) == (row.endpoints, row.pairs)
            pair_frames.update(codes)
            for pair in codes:
                families[pair].add(row.family)
            endpoints += sites
            atoms += n
            counts[row.source] += 1
            peaks.update(k for k in (1, 2, 5, 10, 35, 50) if row.peak <= k)
    assert len(rows) == len(trajectories) == len({r.parent for r in rows}) == len({r.formula for r in rows})
    pairs = xyz.with_name('pairs.csv')
    with pairs.open('w', newline='') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow(['code', 'a', 'b', 'original_support', 'pool_parents', 'pool_families',
                         'independent_parents', 'prototype_families'])
        for code in sorted(available):
            a, b = divmod(code, 100)
            writer.writerow([code, boundary.sym[a], boundary.sym[b], scan.support[code],
                             *available[code], pair_frames[code], len(families[code])])
    return dict(frames=len(rows), atoms=atoms, raw_label_checks=len(rows), frames_by_source=counts,
                unique_trajectories=len(trajectories), unique_parents=len(rows), unique_formulas=len(rows),
                frames_peak_le_eVA=peaks, rare_high_endpoints=endpoints,
                rare_high_frames=sum(bool(r.pairs) for r in rows), rare_high_pair_types=len(pair_frames),
                pairs_ge_parents={k: sum(n >= k for n in pair_frames.values()) for k in (2, 3, 5, 10)},
                pairs_ge_families={k: sum(len(v) >= k for v in families.values()) for k in (2, 3, 5, 10)},
                sha256={path.name: scan.sha(path) for path in (xyz, ledger, pairs)})


def build(root, old, extra, radial, inputs, count, work, dest):
    global boundary, prep, scan, raw, np
    raw = inputs
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(raw), TMPDIR=str(work),
                      CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    os.chdir(old)
    sys.path.insert(0, str(baseline.RECIPE))
    import numpy as np
    import boundary
    import prepare as prep
    import targeted_scan as scan

    init_contacts(old, work)
    audit = freeze(root, old, extra, radial)
    audit.update(url=URL, archive_sha256=ARCHIVE_SHA256, split='train', seed=SEED,
                 sources={member(s): dict(rows=n, sha256=h) for s, (n, h) in SOURCES.items()},
                 selection='One random representative per new AGM parent and reduced formula. Match random source and site count at each slot; prioritize distinct rare/high pair families then prototype rounds.',
                 trajectory='SID minus final integer step; at most one frame per AGM across all sources.',
                 contacts='Non-H, <1 A or <=0.8 summed ASE radii, >=5 eV/A endpoint, <100 co-occurrences in original 131072 OMat24 TRAIN.')
    control, stratified, available = draw(census(audit), count, audit)
    out = work/'publish'
    out.mkdir()
    with ExitStack() as stack:
        txns = {s: stack.enter_context(stack.enter_context(database(s)).begin()) for s in SOURCES}
        for name, rows in (('random', control), ('stratified', stratified)):
            audit[name] = emit(out/name, rows, txns, available)
    text = json.dumps(audit, indent=2, sort_keys=True)+'\n'
    (out/'diverse_audit.json').write_text(text)
    for path in out.rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    out.rename(dest)
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('cache-root', 'million', 'targeted', 'radial', 'raw', 'outdir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--count', type=int, default=65536)
    args = parser.parse_args()
    if not __debug__ or args.count <= 0:
        parser.error('Assertions must be enabled and count must be positive')
    dest = args.outdir.resolve()
    if dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Choose a fresh output directory outside the repository')
    dest.parent.mkdir(parents=True, exist_ok=True)
    inputs = [p.resolve(strict=True) for p in (args.cache_root, args.million, args.targeted, args.radial, args.raw)]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        worker = get_context('fork').Process(target=build, args=(*inputs, args.count, Path(tmp), dest))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)


if __name__ == '__main__':
    main()
