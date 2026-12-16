"""CPU shortlist from prepare_million.py's retained TRAIN census and raw labels.

Run via prepare_targeted.py. MatPES PBE (Kaplan et al., arXiv:2503.04070);
OMat24 (Barroso-Luque et al., arXiv:2410.12771), 241018 TRAIN only.
"""

import csv
import ctypes as ct
import hashlib
import json
import pickle
from collections import Counter
from itertools import combinations_with_replacement
from multiprocessing import get_context
from pathlib import Path

import lmdb
import numpy as np
import pyarrow.parquet as pq
from ase.data import covalent_radii
from boundary import formula, heads
from census import mat, raw, read, sha, sources
from geometry import decode
from prepare import COLS


def load_pickle(path):
    with path.open('rb') as f:
        return pickle.load(f)


def init(million, out):
    global old, work, banned, vocab, support, rare, test, pairs, counts, base_ids
    old, work = million, out
    base, _, banned, vocab = load_pickle(old / 'tmp/boundary.pkl')
    # The original 131,072 OMat24 compositions, before the two appends.
    support = np.zeros(10000, np.int32)
    for *_, z in base[1][:131072]:
        for a, b in combinations_with_replacement(sorted(set(z)), 2):
            support[100*a+b] += 1
    rare = (support < 100).astype(np.uint8)
    test = ct.CDLL(str(work / 'contacts.so')).contacts
    test.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p]*7
    test.restype = ct.c_int
    pairs = (ct.c_int * (120*119//2))()
    counts = (ct.c_int * 3)()
    base_ids = {}
    for head in heads:
        with (old / f'{head}.csv').open() as f:
            for row in csv.DictReader(f):
                base_ids[row['uid']] = bytes.fromhex(row['raw_mic_sha256'] + row['frame_sha256'])
    assert len(base_ids) == 1048576


def contacts(z, c, p, f):
    c, p, f = (np.ascontiguousarray(x, dtype=np.float64) for x in (c, p, f))
    assert c.size == 9 and p.shape == f.shape == (len(z), 3) and max(z) < 100
    n = test(len(z), z, c.ctypes.data, p.ctypes.data, f.ctypes.data,
             covalent_radii.ctypes.data, rare.ctypes.data, pairs, counts)
    if n < 0:
        return None
    return (*counts, tuple(sorted(set(pairs[:n]))))


def scan_shard(name):
    # Restrict the search, not the measured definition: unary cells, possible
    # rare contacts, or >=2 non-H light sites (B/C/N/O/F, etc.) for short bonds.
    digest, groups = load_pickle(old / 'tmp' / (name + '.pkl'))
    path = raw / name
    assert digest == sources[name]['sha256'] == sha(path)
    candidates = []
    stats = Counter()
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for (pid, z), keys in groups.items():
            pure = z[0] == z[-1]
            if pure and z[0] == 7:
                stats['N_prefiltered'] += len(keys)
            if not vocab.issuperset(z):
                continue
            if not pure and sum(1 < a <= 10 for a in z) < 2 and not any(
                rare[100*a+b] for a, b in combinations_with_replacement(sorted(set(z)-{1}), 2)
            ):
                continue
            parent = f'agm{pid:09d}'
            if parent in banned[1]:
                continue
            form = formula(z)
            if form in banned[2]:
                continue
            for key, peak in keys:
                if peak > 50:
                    continue
                r = read(txn.get(str(key).encode()))
                uid = r['data']['sid']
                assert uid.startswith(parent+'_') and z == bytes(sorted(r['numbers']))
                if uid in base_ids or uid in banned[0]:
                    continue
                stats['examined'] += 1
                detail = contacts(bytes(r['numbers']), r['cell'], r['positions'], r['forces'])
                if not detail or (not pure and not any(detail[:3])):
                    continue
                short, nn, sites, codes = detail
                family = r['data']['parent_prototype_label'].split(':')[0]
                candidates.append((name, key, parent, form, family, pure, short, nn, sites, codes, peak))
                stats['unary'] += pure
                stats['pure_N'] += pure and z[0] == 7
                stats['sub_A'] += bool(short)
                stats['near_NN'] += bool(nn)
                stats['rare'] += bool(codes)
    return stats, candidates


def prefix_task(task):
    # prepare_million's .bin rows carry the union of raw and XYZ hashes.
    evidence = []
    for row in load_pickle(old / 'tmp' / f'{task}.bin'):
        uid = row[3]
        if uid not in base_ids:
            continue
        assert row[-2][0] + hashlib.sha256(row[-1]).digest() == base_ids[uid]
        size, h, *lines = row[-1].splitlines()
        z, cell, pos, force, *_ = decode((size, h, lines))
        detail = contacts(z, cell, pos, force)
        assert detail is not None
        evidence.append((uid, row[-2], z[0] if min(z) == max(z) else 0, detail))
    return evidence


def scan():
    summary = Counter()
    with get_context('fork').Pool(16) as pool, (work / 'candidates.pkl').open('wb') as fp:
        for i, (stats, rows) in enumerate(pool.imap(scan_shard, sorted(sources)), 1):
            summary.update(stats)
            pickle.dump(rows, fp, protocol=5)
            if i % 200 == 0:
                print(i, summary)
    print('candidates', summary)
    (work / 'candidate_counts.json').write_text(json.dumps(summary, sort_keys=True))


def prefix():
    with get_context('fork').Pool(16) as pool, (work / 'prefix.pkl').open('wb') as fp:
        for head in heads:
            tasks = json.loads((old / f'tmp/{head}.json').read_text())['tasks']
            n = 0
            for rows in pool.imap(prefix_task, tasks):
                pickle.dump((head, rows), fp, protocol=5)
                n += len(rows)
            print('prefix', head, n)
            assert n == (327680 if head == 'matpes' else 720896)


def matpes_candidates():
    # All MatPES TRAIN rows not in the million, even 120-site elemental N.
    offset = 0
    for batch in pq.ParquetFile(mat).iter_batches(columns=COLS, use_threads=False, batch_size=4096):
        keys = [i for i, uid in enumerate(batch.column('matpes_id').to_pylist()) if uid not in base_ids]
        if keys:
            yield from zip((offset+i for i in keys), batch.take(keys).to_pylist(), strict=True)
        offset += len(batch)
