#!/usr/bin/env python3
"""Expand bp100/random TRAIN with fresh OMat24 static parents; Linux CPU only.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771 (CC BY 4.0).
Requires the retained prepare_million.py TRAIN census, its raw 241018 LMDBs,
purge_diverse.py release and PhononDB development index. No held-out labels.
The two alternative appends have matching (temperature, sites) in each slot.
Insert ONE before the three protected OMat24 tail blocks, not after them.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_million as baseline
from phonondb_pairs import BASE, PINS
from phonondb_pairs import boundary as exclusions
from phonondb_replay import PANEL, checked

SEED = 'loup-f-bp100-growth-1'
MEMBERS = 'a3a6e560473cd86456d111abc5e0b4102ee5ed8cc6bec05ab3d6015dce1fa7cd'


# Only these earlier TRAIN archives can share formulas. All earlier parents,
# and the formulas of every other historical XYZ (including discarded probes),
# are excluded. Entries refer to the digest-pinned pool, not filesystem globs.
TRAIN = {
    'loup-f-balance/data/omat24.xyz', 'loup-f-capacity/data/train.xyz', 'loup-f-mp/data/omat24.xyz',
    'loup-f-context/replayed/train/matpes.xyz', 'loup-f-context/replayed/train/omat24.xyz',
    'loup-f-frontier/Generalization/extension1/additional131072.xyz',
    'loup-f-qualify/Prototype/frontier/train262144.xyz', 'loup-f-overlap/coverage/train.xyz',
    'loup-f-throughput/perf/archive/data/matpes128k/train.xyz',
    'loup-f-throughput/perf/archive/data/omat24_128k/train.xyz',
    'loup-f-scale/matpes32k/train32768.xyz', 'loup-f-scale/omat24_32k/train.xyz',
    *(f'loup-f-qualify/Tails/data/{arm}.xyz' for arm in ('aug', 'high', 'rare', 'robust', 'trim')),
    'loup-f-qualify/Tails/added.xyz',
}


def historical(root, workers, parents, held):
    path = root/'loup-f-long120/panel/pool.json'
    baseline.require_hash(path, history.INVENTORY)
    text = path.read_text()
    inputs, _ = json.JSONDecoder().raw_decode(text, re.search(r'"inputs":\s*', text).end())
    files = {v['sha256']: k for k, v in inputs.items() if k.endswith('.xyz')}
    assert len(files) == 164 and TRAIN.issubset(files.values())
    with get_context('fork').Pool(min(workers, 8)) as pool:
        jobs = [(root/p, h) for h, p in files.items()]
        for path, rows in zip(files.values(), pool.imap(history.xyz_index, jobs), strict=True):
            for parent, formula in rows:
                parents.add(parent)
                if path not in TRAIN:
                    held.add(formula)


class CensusReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('expected builtin census data only')


def freeze(root, workers):
    vocab, parents, held, _ = exclusions(root)
    historical(root, workers, parents, held)
    source = json.loads(baseline.load('million_sources.json', baseline.SOURCE_SHA256))
    for paths in boundary.evals.values():
        for path in paths:
            baseline.require_hash(path, source['inputs'][str(path.relative_to(root))])
            for _, parent, form, _ in boundary.rows(path):
                parents.add(parent)
                held.add(form)
    with checked(root/'loup-f2-data/harmonic-dev/cart/index.csv', PANEL).open() as f:
        for row in csv.DictReader(f):
            if row['split'] == 'dev':
                held.add(row['reduced_formula'])
    # Seen stems deliberately occur in TRAIN. Veto every other locked stem,
    # including all 28 certified against the purged prefix. All new rows are
    # annotated, so no anonymous-composition surrogate is needed here.
    with (root/'loup-f2-data/independent/locked/records.csv').open() as f:
        stems = {r['prototype_stem'] for r in csv.DictReader(f) if r['tier'] != 'seen'}
    forms, hashes = set(), set()
    manifest = json.loads((root/BASE/'manifest.json').read_text())
    for block in manifest['inputs'].values():
        info = block['csv']
        with checked(root/info['path'], info['sha256']).open() as f:
            for row in csv.DictReader(f):
                parents.add(row['parent'])
                forms.add(row['reduced_formula'])
                hashes.add(bytes.fromhex(row['raw_mic_sha256']))
    assert len(stems) == 254 and len(vocab) == 83
    return {boundary.Z[s] for s in vocab}, parents, held, stems, forms, hashes


def shortlist():
    # Deterministic random min-key reservoir. The retained per-shard census
    # proposes keys only; verify the LMDB digests and raw labels in extract().
    rng = random.Random(SEED)
    best = {}
    for name in sorted(census.sources):
        meta = census.sources[name]
        assert meta['split'] == 'train' and '/241018/omat/train/' in meta['url']
        with (Path('tmp')/(name+'.pkl')).open('rb') as f:
            digest, groups = CensusReader(f).load()
        assert digest == meta['sha256']
        for (pid, z), keys in groups.items():
            parent = f'agm{pid:09d}'
            if parent in prep.banned_parents or not prep.vocab.issuperset(z):
                continue
            if boundary.formula(z) in prep.blocked:
                continue
            for key, peak in keys:
                if peak <= 50:
                    rank = rng.getrandbits(64)
                    if pid not in best or rank < best[pid][0]:
                        best[pid] = rank, name, key
    batches = defaultdict(list)
    for pid, (rank, name, key) in best.items():
        batches[name].append((key, pid, rank))
    print('Proposed fresh parents:', len(best), 'shards:', len(batches), flush=True)
    return sorted(batches.items())


def extract(task):
    name, keys = task
    path = census.raw/name
    baseline.require_hash(path, census.sources[name]['sha256'])
    counts = Counter()
    rows = []
    with census.lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
        for key, pid, rank in keys:
            r = census.read(txn.get(str(key).encode()))
            family = r['data']['parent_prototype_label'].split(':')[0]
            if not family or family in reserved_stems:
                counts['prototype'] += 1
                continue
            row = prep.record(False, r, name, key, -1)
            if isinstance(row, str):
                counts[row] += 1
                continue
            _, _, _, uid, parent, form, _, temp, n, peak, d, v, recip, keys6, text = row
            assert parent == f'agm{pid:09d}' and peak <= 50
            if keys6[0] in prefix_mic:
                counts['duplicate_prefix'] += 1
                continue
            # Rejoin the emitted record with the raw TRAIN row, independently
            # of its cached census key. Uncorrected DFT energy and ASE stress.
            size, header, *atoms = text.splitlines()
            z, cell, pos, force, e, stress = prep.decode((size, header, atoms))
            assert boundary.identity(header) == (uid, parent) and bytes(r['numbers']) == z
            assert np.array_equal(r['cell'], cell) and np.array_equal(r['forces'], force) and e == r['energy']
            assert np.array_equal(stress, np.asarray(r['stress'])[[0,5,4,5,1,3,4,3,2]])
            shift = (pos-r['positions']) @ np.linalg.inv(cell)
            assert np.abs((shift-np.rint(shift)) @ cell).max() < 1e-10
            rows.append((rank, parent, form, family, temp, n, keys6, key, uid, peak, d, v, recip, text))
    return name, counts, rows


def select(pool, count, previous):
    if len(pool) < count:
        raise ValueError(f'not enough eligible fresh structures: {len(pool)} < {count}')
    control = list(range(count))
    # First occurrence in hash order of every previously unseen formula,
    # then one per (formula, stem), then other fresh parents. Never use RMSE.
    bins = defaultdict(list)
    known = set()
    for i, row in enumerate(pool):
        _, _, form, stem, temp, n = row[:6]
        level = 0 if form not in previous else 1 if (form, stem) not in known else 2
        bins[temp, n, level].append(i)
        previous.add(form)
        known.add((form, stem))
    rng = random.Random(SEED+'-slots')
    slots = {}
    for i in control:
        key = pool[i][4:6]
        if key not in slots:
            choices = []
            for level in range(3):
                group = bins[(*key, level)]
                rng.shuffle(group)
                choices.extend(group)
            slots[key] = iter(choices)
    diverse = [next(slots[pool[i][4:6]]) for i in control]
    return control, diverse


def emit(out, pool, selection, previous):
    out.mkdir()
    formulas, families, pairs, parents = set(), set(), set(), set()
    atoms, peaks, temps = 0, Counter(), Counter()
    xyz, ledger = out/'omat24.xyz', out/'omat24.csv'
    with xyz.open('xb') as f, ledger.open('x', newline='') as fp:
        wr = csv.writer(fp, lineterminator='\n')
        wr.writerow(['frame', 'shard', 'key', 'uid', 'parent', 'reduced_formula', 'family', 'temperature_K',
                     'sites', 'peak_eVA', 'min_A', 'volume_A3_per_atom', 'reciprocal_max', 'raw_mic_sha256',
                     'frame_sha256'])
        for i, j in enumerate(selection):
            _, parent, form, stem, temp, n, hashes, key, uid, peak, d, v, recip, text, shard = pool[j]
            assert parent not in parents and parent not in prep.banned_parents
            assert form not in prep.blocked and stem not in reserved_stems
            parents.add(parent)
            formulas.add(form)
            families.add(stem)
            pairs.add((form, stem))
            atoms += n
            temps[temp] += 1
            peaks.update(k for k in (1, 5, 10, 35) if peak >= k)
            wr.writerow([i, shard, key, uid, parent, form, stem, temp, n, peak, d, v, recip,
                         hashes[0].hex(), hashlib.sha256(text).hexdigest()])
            f.write(text)
    return {'unique_parents': len(parents), 'atoms': atoms, 'formulas': len(formulas),
            'formulas_new_to_both_arms': len(formulas-previous), 'stems': len(families),
            'distinct_formula_stems': len(pairs), 'peak_at_least_eV_A': peaks, 'temperatures': temps,
            'sha256': {p.name: census.sha(p) for p in (ledger, xyz)}}


def build(root, out, count, workers):
    global prefix_mic, reserved_stems
    prep.vocab, prep.banned_parents, prep.blocked, reserved_stems, previous, prefix_mic = freeze(root, workers)
    # UID begins with its excluded AGM parent. The million raw-row helper
    # never uses the original-prefix branch with index -1.
    prep.banned_ids = set()
    jobs = shortlist()
    counts, pool = Counter(), []
    with get_context('fork').Pool(workers) as workers_pool:
        for name, rejected, rows in workers_pool.imap(extract, jobs):
            counts.update(rejected)
            pool.extend((*r, name) for r in rows)
    pool.sort(key=lambda r: (r[0], r[1]))
    seen = set()
    kept = 0
    for row in pool:
        if not seen.isdisjoint(row[6]):
            counts['duplicate_append'] += 1
            continue
        seen.update(row[6])
        pool[kept] = row
        kept += 1
    del pool[kept:]
    assert len(pool)+sum(counts.values()) == sum(len(keys) for _, keys in jobs)
    print('Eligible', len(pool), 'rejected', counts, flush=True)
    control, novel = select(pool, count, previous.copy())
    assert all(pool[i][4:6] == pool[j][4:6] for i, j in zip(control, novel, strict=True))
    audit = {'seed': SEED, 'bp100_sha256': PINS[BASE+'manifest.json'], 'members_sha256': MEMBERS,
             'historical_pool_sha256': history.INVENTORY, 'blocked_formulas': len(prep.blocked),
             'blocked_parents': len(prep.banned_parents), 'harmonic_dev_index_sha256': PANEL,
             'locked_stems_excluded': len(reserved_stems), 'eligible': len(pool), 'rejected': counts,
             'matched_slots': count, 'shared_frames': len(set(control).intersection(novel)),
             'random': emit(out/'random', pool, control, previous),
             'novel': emit(out/'novel', pool, novel, previous)}
    text = json.dumps(audit, indent=2, sort_keys=True, allow_nan=False)+'\n'
    (out/'growth.json').write_text(text)
    print(text)


def main():
    global boundary, census, history, prep, np
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache_root', type=Path)
    cli.add_argument('outdir', type=Path)
    cli.add_argument('--count', type=int, default=753664)
    cli.add_argument('--workers', type=int, default=10)
    args = cli.parse_args()
    root, dest = args.cache_root.resolve(strict=True), args.outdir.resolve()
    if not __debug__ or dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        cli.error('enable assertions and choose a fresh directory outside the repository')
    if args.count < 1 or args.workers < 1:
        cli.error('count and workers must be positive')
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'),
                      CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    os.chdir(root/'loup-f-million/data')
    baseline.require_hash(Path('members.json'), MEMBERS)
    sys.path.insert(0, str(baseline.RECIPE))
    import boundary
    import census
    import holdout_history as history
    import numpy as np
    import prepare as prep

    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'release'
        out.mkdir()
        build(root, out, args.count, args.workers)
        out.rename(dest)


if __name__ == '__main__':
    main()
