"""CPU coverage census for prepare_radial.py; imports require million_data on sys.path.

OMat24 (Barroso-Luque et al., arXiv:2410.12771), 241018 TRAIN only.
MatPES (Kaplan et al., arXiv:2503.04070) is part of the frozen prefix only.
"""

import csv
import ctypes as ct
import json
from collections import Counter
from itertools import islice
from multiprocessing import get_context

import lmdb
import numpy as np
from ase.data import covalent_radii

import boundary
import prepare as prep
import prepare_million as baseline
from census import prefix, raw, read, root, sha, sources
from targeted_scan import load_pickle

TARGETED_SHA256 = '9570be5481074c3a0f88bb8b7abdd9363feaf184b61bd4ef80e777ed60b2e4a6'
WORKERS = 16


def environments(z, c, p):
    c, p = (np.ascontiguousarray(x, dtype=np.float64) for x in (c, p))
    assert c.size == 9 and p.shape == (len(z), 3) and max(z) < 100
    n = count(len(z), z, c.ctypes.data, p.ctypes.data, covalent_radii.ctypes.data, codes)
    return set(codes[:n]) if n > 0 else None


def freeze(million, targeted, lib):
    global old, count, codes, ids, parents, forms, prior_mic, held, vocab, prior, audit
    old = million
    count = ct.CDLL(str(lib)).environments
    count.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p]*4
    count.restype = ct.c_int
    codes = (ct.c_int * 120)()
    src = json.loads(baseline.load('million_sources.json', baseline.SOURCE_SHA256))
    index = src['omat24']
    rows = csv.DictReader(baseline.load(index['member_index'], index['index_sha256']).splitlines())
    names = set()
    for row in rows:
        name = row.pop('shard')
        assert row['split'] == 'train' and '/241018/omat/train/' in row['url']
        assert all(str(sources[name][k]) == val for k, val in row.items())
        assert sources[name]['calc_id'] == row['member'].split('/')[0]
        names.add(name)
    assert names == sources.keys()
    for path, digest in src['inputs'].items():
        baseline.require_hash(root / path, digest)
    pins = json.loads(baseline.load('targeted_audit.json', TARGETED_SHA256))
    ids, parents, forms, prior_mic = set(), set(), set(), set()
    prior = Counter()
    with get_context('fork').Pool(WORKERS) as pool:
        for directory, tag in ((million, 'prefix'), (targeted, 'extra')):
            for head in boundary.heads:
                for ext in ('csv', 'xyz'):
                    baseline.require_hash(directory/f'{head}.{ext}', pins[head][f'{tag}_{ext}_sha256'])
                with (directory/f'{head}.csv').open() as fp:
                    for row in csv.DictReader(fp):
                        ids.add(row['uid'])
                        parents.add(row['parent'])
                        forms.add(row['reduced_formula'])
                        prior_mic.add(bytes.fromhex(row['raw_mic_sha256']))
                frames = boundary.frames(directory/f'{head}.xyz')
                batches = iter(lambda: list(islice(frames, 1024)), [])
                for counts in pool.imap(prefix_coverage, batches):
                    prior.update(counts)
                print('prefix', tag, head, len(ids), len(forms), len(prior), flush=True)
    assert len(ids) == len(prior_mic) == 1081344
    vocab = {a for path in prefix for *_, z in boundary.rows(path) for a in z}
    assert len(vocab) == 83
    # Do not decode evaluation energies, forces or stresses. Only identities,
    # composition and lattice/coordinates enter the exclusion set.
    held = set()
    held_ids, held_parents, held_forms, novel = set(), set(), set(), set()
    total = 0
    for panel, paths in boundary.evals.items():
        for head, path in zip(boundary.heads, paths, strict=True):
            for n, h, lines in boundary.frames(path):
                uid, parent = boundary.identity(h)
                cell = np.fromstring(h.split(b'Lattice="')[1].split(b'"')[0], sep=' ').reshape(3, 3)
                fields = [line.split(None, 4) for line in lines]
                z = bytes(boundary.Z[a[0].decode()] for a in fields)
                pos = np.array([a[1:4] for a in fields], float)
                assert len(z) == int(n) and b'pbc="T T T"' in h
                held.update(prep.geometry(z, cell, pos)[0])
                form = boundary.formula(bytes(sorted(z)))
                held_ids.add(uid)
                held_parents.add(parent)
                held_forms.add(form)
                if (panel, head) == ('long120', 'omat24'):
                    novel.add(form)
                total += 1
    assert len(novel) == 3072 and total == 23885
    assert ids.isdisjoint(held_ids) and parents.isdisjoint(held_parents) and forms.isdisjoint(novel)
    audit = dict(source_manifest='million_sources.json', source_sha256=baseline.SOURCE_SHA256,
                 prefix_manifest='targeted_audit.json', prefix_sha256=TARGETED_SHA256,
                 frozen_evaluation_frames=total, long120_omat24_still_novel_formulas=len(novel),
                 prefix_frames=len(ids), prefix_formulas=len(forms), prefix_parents=len(parents))
    ids.update(held_ids)
    parents.update(held_parents)
    forms.update(held_forms)
    prep.vocab = vocab
    prep.banned_ids, prep.banned_parents, prep.blocked = ids, parents, forms
    prep.original = []


def prefix_coverage(frames):
    support = Counter()
    for frame in frames:
        feature = environments(*prep.decode(frame)[:3])
        assert feature
        support.update(feature)
    return support


def shard(name):
    # A trusted prepare_million TRAIN census provides a cheap index into the
    # pinned raw source. Retain the gentlest rattle per shard/parent/composition.
    digest, groups = load_pickle(old/'tmp'/(name+'.pkl'))
    path = raw/name
    assert digest == sources[name]['sha256'] == sha(path)
    result = []
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        for (pid, z), keys in groups.items():
            parent = f'agm{pid:09d}'
            if parent in parents or not vocab.issuperset(z):
                continue
            form = boundary.formula(z)
            if form in forms:
                continue
            key, peak = min(keys, key=lambda x: (x[1], x[0]))
            if peak > 50:
                continue
            r = read(txn.get(str(key).encode()))
            data = r['data']
            assert data['sid'].startswith(parent+'_') and z == bytes(sorted(r['numbers']))
            if data['sid'] in ids:
                continue
            envs = environments(bytes(r['numbers']), r['cell'], r['positions'])
            if not envs:
                continue
            family = data['parent_prototype_label'].split(':')[0]
            result.append((peak, parent, form, family, name, key, tuple(sorted(envs))))
    return result


def candidates():
    rows = []
    with get_context('fork').Pool(WORKERS) as pool:
        for i, batch in enumerate(pool.imap(shard, sorted(sources)), 1):
            rows.extend(batch)
            if i % 250 == 0:
                print('shards', i, 'candidates', len(rows), flush=True)
    print('candidate peaks (ceil eV/A)', Counter(int(np.ceil(r[0])) for r in rows), flush=True)
    audit.update(train_shards=len(sources), candidate_rows=len(rows))
    return rows
