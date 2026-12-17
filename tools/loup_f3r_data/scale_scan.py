#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only, resumable raw scan for the nested same-parent OMat24 scale control.

Barroso-Luque et al. arXiv:2410.12771 (CC BY 4.0), 241018 TRAIN only.
Source rows carry labels interleaved with metadata. Extract only identity fields
until an exact join to the signed G allow-list; novel tickets never open labels.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib
from collections import Counter, defaultdict
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers

import scale_base as base
from scale_base import HOME, WORK, RAW, require, pinned, digest, save

GATE = Path(__file__).resolve().parents[1]/'loup_f_gate1'
RECIPE = GATE/'million_data'
BOUNDARY = HOME/'loup-f3r-scale-boundary-v1'
SCAN = WORK/'scan'
TAG = re.compile(r'agm\d+_([A-Z0-9]+_\d+_spg\d+)_')
# Full 256-bit identity digests, not truncated rank keys. Shard is the
# zero-based position in the lexicographically sorted signed member names.
DTYPE = np.dtype([('pid','<u4'),('shard','<u2'),('key','<u4'),('temp','u1'),('sites','u1'),
                  ('uid','V32'),('mic','V32'),('xyz','V32'),('grid','V32')])


def init():
    global prep, history, lock, boundary, census, geom, names, sources, provenance
    require(__debug__ and WORK.resolve() == WORK and not base.RELEASE.exists(), 'unavailable workspace')
    os.umask(0o077)
    os.chdir(WORK)
    os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=str(WORK), LOUPF_DATA_ROOT=str(HOME), LOUPF_TRAIN_LMDB=str(RAW))
    sources = base.members()
    names = sorted(sources)
    link = WORK/'members.json'
    if not link.exists():
        link.symlink_to(base.MEMBERS)
    require(link.resolve() == base.MEMBERS, 'member symlink')
    sys.path[:0] = [str(RECIPE), str(GATE)]
    so = WORK/'tmp/geometry.so'
    so.parent.mkdir(exist_ok=True)
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared', RECIPE/'geometry.cpp', '-o', so], check=True)
    import boundary, census, geometry as geom, prepare as prep, holdout_history as history, lock_diverse as lock
    lock.census = census
    require(census.sources == sources, 'TRAIN member map')
    provenance = {f.name:digest(f) for f in [Path(__file__),Path(base.__file__),so,RECIPE/'geometry.cpp',
                  *(Path(m.__file__) for m in (boundary,census,geom,prep,history,lock))]}


def authorization(sha):
    manifest = json.loads(pinned(BOUNDARY/'boundary.json', sha).read_text())
    path = pinned(BOUNDARY/'parents.csv', manifest['parents_sha256'])
    allow = {}
    with path.open(newline='') as f:
        rows = csv.reader(f)
        require(next(rows) == ['parent','reduced_formula','sites','stem','tag'], 'wrong allow-list')
        for parent,form,n,stem,tag in rows:
            require(parent not in allow and form and stem and tag and history.stem_shape(stem) == history.shape(form), parent)
            allow[parent] = (form,int(n),stem,tag)
    return allow


def originals():
    global old_keys, old_ids, old_mic, vocab, prior_forms, prior_parents
    old_keys, old_ids, old_mic = defaultdict(set), set(), set()
    prior_forms, prior_parents, vocab = set(), set(), set()
    with pinned(base.FRAMES,base.FRAME_PIN).open(newline='') as f:
        rows = csv.reader(f)
        header = next(rows)
        require(header[5:10] == ['shard','key','uid','parent','reduced_formula'] and header[16] == 'raw_mic_sha256',
                'prior schema')
        for r in islice(rows, 2019167):
            shard,key,uid,parent,form = r[5:10]
            if shard in sources:
                old_keys[shard].add(int(key))
            old_ids.add(uid)
            old_mic.add(bytes.fromhex(r[16]))
            prior_parents.add(parent)
            if form not in prior_forms:
                prior_forms.add(form)
                vocab.update(atomic_numbers[s] for s in re.findall('[A-Z][a-z]?',form))
    require(len(old_ids) == 2019167 and len(vocab) == 83 and sum(map(len,old_keys.values())) == 1638349,
            ('frozen TRAIN join', len(old_ids), len(vocab), sum(map(len,old_keys.values()))))


def metadata(blob, uid, parent, source):
    z = bytes(lock.array(blob,'numbers'))
    if not 2 <= len(z) <= 64 or not vocab.issuperset(z):
        return 'size_vocab'
    label = lock.META['parent_prototype_label'].search(blob)
    family = label[1].decode() if label else ''
    stem = family.partition(':')[0]
    tag = TAG.match(uid)
    form = boundary.formula(bytes(sorted(z)))
    if not tag or history.stem_shape(stem) != history.shape(form):
        return 'unknown_prototype'
    full = lock.field(blob,'parent_id')
    require(uid.startswith(full+'_') and parent == full.partition('_')[0] and f'_{source}_' in uid
            and lock.field(blob,'task_type') == 'Static' and lock.field(blob,'calc_id') == source, uid)
    return z, form, family, stem, tag[1]


def quality(blob, uid, source, z, family):
    r = census.orjson.loads(blob)
    d = r['data']
    require(d['calc_id'] == source and d['task_type'] == 'Static' and d['sid'] == uid
            and uid.startswith(d['parent_id']+'_') and d['parent_prototype_label'] == family
            and z == bytes(r['numbers']), 'raw join drift')
    n = len(z)
    c, pos, f, stress = (np.asarray(r[k], dtype=np.float64) for k in ('cell','positions','forces','stress'))
    require(c.shape == (3,3) and pos.shape == f.shape == (n,3) and stress.shape == (6,), 'raw arrays')
    if r['pbc'] != [True]*3 or not all(np.isfinite(v).all() for v in (c,pos,f,stress,r['energy'])):
        return 'nonfinite_or_pbc'
    norm2 = np.einsum('ij,ij->i',f,f)
    peak = float(norm2.max())**.5
    maxstress = float(abs(stress).max())
    if not -30 <= r['energy']/n <= 5 or peak > 50 or maxstress > 2:
        return 'label_bounds'
    drift = float(np.linalg.norm(f.sum(axis=0))/n)
    if drift > .001:
        return 'drift'
    if not 3*n <= abs(np.linalg.det(c)) <= 120*n or np.linalg.norm(np.linalg.inv(c),axis=0).max() > 1:
        return 'cell'
    keys, distance, _, vpa, recip, wrapped = geom.geometry(z,c,pos)
    if distance < .75:
        return 'short_contact'
    if keys[0] in old_mic:
        return 'old_mic'
    return keys, r, c, wrapped, peak, distance, vpa, recip, norm2, drift, maxstress


def task(j):
    name = names[j]
    pin = sources[name]
    source = pin['calc_id']
    out = SCAN/f'{j:04d}.bin'
    prospective = out.with_suffix('.csv')
    receipt = out.with_suffix('.json')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        require(saved['contract'] == contract and saved['member'] == name, 'incompatible checkpoint')
        pinned(out,saved['sha256'])
        pinned(prospective,saved['metadata_sha256'])
        return saved['counts']
    counts = Counter()
    keys = old_keys.get(name,())
    temp = (300,500,1000).index(pin['sampling_K'])
    tickets = np.empty(pin['rows'], dtype=DTYPE)
    with lock.database(pinned(RAW/name, pin['sha256'])) as env, env.begin() as txn, prospective.open('w') as ids:
        for k,raw in txn.cursor():
            if not k.isdigit():
                continue
            key = int(k)
            if key in keys:
                counts['train_key'] += 1
                continue
            blob = zlib.decompress(raw)
            uid = lock.field(blob,'sid')
            parent = uid.partition('_')[0]
            expected = allowed.get(parent)
            if not expected and parent in prior_parents:
                counts['blocked_train_parent'] += 1
                continue
            if uid in old_ids:
                counts['train_uid'] += 1
                continue
            meta = metadata(blob,uid,parent,source)
            if isinstance(meta,str):
                counts[meta] += 1
                continue
            z, form, family, stem, tag = meta
            if not expected:
                if form in prior_forms:
                    counts['other_parent_seen_formula'] += 1
                else:
                    # No structure, label or admission here. Project this fenced
                    # identity list separately against all prospective vetoes.
                    ids.write(f'{j},{key},{uid},{form},{len(z)},{stem},{tag}\n')
                    counts['metadata_only'] += 1
                continue
            if expected != (form,len(z),stem,tag):
                counts['lineage_mismatch'] += 1
                continue
            result = quality(blob,uid,source,z,family)
            if isinstance(result,str):
                counts[result] += 1
                continue
            tickets[counts['candidate']] = (int(parent[3:]),j,key,temp,len(z),hashlib.sha256(uid.encode()).digest(),*result[0])
            counts['candidate'] += 1
    require(sum(counts.values()) == pin['rows'] and counts['train_key'] == len(keys), (name,counts))
    tickets[:counts['candidate']].tofile(out)
    save(receipt,dict(contract=contract,member=name,counts=counts,sha256=digest(out),metadata_sha256=digest(prospective)))
    return counts


def scan(sha, workers, pilot):
    global allowed, contract
    init()
    allowed = authorization(sha)
    originals()
    require(allowed.keys() <= prior_parents, 'not a G allow-list')
    SCAN.mkdir(exist_ok=True)
    config = dict(code=provenance, members=base.MEMBER_PIN, boundary=sha, frames=base.FRAME_PIN,
                  numpy=np.__version__, python=sys.version, fields=DTYPE.descr)
    contract = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    print('Allowed parents',len(allowed),'members',len(names),'contract',contract,flush=True)
    total = Counter()
    # Coprime stride spans all temperatures from the first worker batch.
    order = [(j*487)%len(names) for j in range(len(names))]
    require(len(set(order)) == len(names), 'shard stride')
    with get_context('fork').Pool(workers) as pool:
        for i,counts in enumerate(pool.imap(task, order[:pilot]),1):
            total.update(counts)
            if i%100 == 0 or i in (4,16,40):
                print(i,dict(total),flush=True)
    print('Totals',dict(total),flush=True)
    if not pilot:
        require(sum(total.values()) == 11319164, 'incomplete TRAIN')
        save(SCAN/'inventory.json',dict(config=config,contract=contract,counts=total,allowed=len(allowed),
              receipts=[digest(SCAN/f'{i:04d}.json') for i in range(len(names))]))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('boundary_sha256')
    p.add_argument('--workers',type=int,choices=range(1,21),default=16)
    p.add_argument('--pilot',type=int,choices=range(1,33))
    a = p.parse_args()
    scan(a.boundary_sha256, a.workers, a.pilot)
