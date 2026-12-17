#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Freeze the unchanged G bytes and TRAIN identity ledger for scale v1.

Use a fresh private workspace directly under the workstation home. No DEV
rows are parsed. MatPES stays in its original location, symlinked read-only.
"""
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

HOME = Path('/mnt/homes/zwingel')
WORK = HOME/'loup-f3r-scale-work-v1'
RELEASE = HOME/'loup-f3r-scale-v1'
G = HOME/'loup-f3r-curated-v1'
FRAMES = HOME/'loup-f3r-integrity/v1/frames.csv'
G_PIN = 'f2cf0d1194cf9d3374ade023fe4165eacf3827223748984fc6191577c7490bf6'
FRAME_PIN = 'c9b65650e64e94e41b17c093a28dfc14f03add146ab199e5b75a3242c69b4430'
MEMBERS = HOME/'loup-f-million/data/members.json'
RAW = HOME/'loup-f-balance/data/raw'
MEMBER_PIN = 'a3a6e560473cd86456d111abc5e0b4102ee5ed8cc6bec05ab3d6015dce1fa7cd'
ORDINARY, PROTECTED, MP = 1474560, 229325, 315276
ADD3, ADD5 = 980839, 2000000
FIELDS = ('frame shard key uid parent reduced_formula family sites peak_eVA min_A volume_A3_per_atom '
          'reciprocal_max weight raw_mic_sha256 frame_sha256 trajectory step source edition '
          'byte_offset bytes low_sites high_sites raw_row_sha256 file drift_eVA max_abs_stress_eVA3').split()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        while data := f.read(4 << 20):
            h.update(data)
        return h.hexdigest()


def pinned(path, sha):
    require(digest(path) == sha, f'pin mismatch: {path}')
    return path


def info(path, n):
    return dict(sha256=digest(path), bytes=path.stat().st_size, frames=n)


def save(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def line(row):
    text = ','.join(map(str, row)) + '\n'
    require('"' not in text and '\r' not in text and text.count('\n') == 1 and text.count(',') == len(FIELDS)-1,
            'ambiguous index row')
    return text.encode()


def members():
    pins = json.loads(pinned(MEMBERS, MEMBER_PIN).read_text())
    require(len(pins) == 1408 and sum(p['rows'] for p in pins.values()) == 11319164, 'wrong TRAIN supply')
    for name, p in pins.items():
        src = p['calc_id']
        base = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/'
        require(name == Path(name).name and p['sampling_K'] in (300, 500, 1000) and p['split'] == 'train'
                and src == f"rattled-{p['sampling_K']}-subsampled" and p['url'] == base+src+'.tar.gz'
                and p['member'].startswith(src+'/db_'), name)
    return pins


def base():
    os.umask(0o077)
    require(__debug__ and WORK.resolve() == WORK and not RELEASE.exists(), 'need private, unpublished workspace')
    directory = WORK/'base'
    directory.mkdir(exist_ok=True)
    c = json.loads(pinned(G/'curation.json', G_PIN).read_text())
    pins = c['variants']['G']
    sources = members()
    removed = {x['uid'] for x in c['removed']}
    require(len(removed) == 6, 'changed guard')
    output = dict(curation=G_PIN, frames=FRAME_PIN, members=MEMBER_PIN, script=digest(Path(__file__)),
                  matpes=pins['matpes'], omat24=pins['omat24'], files={}, stats={})
    with pinned(FRAMES, FRAME_PIN).open(newline='') as fp, pinned(G/'index.csv', c['index']['sha256']).open() as idx:
        rows = csv.reader(fp)
        columns = next(rows)
        require(next(idx).startswith('head,index,block,frame,uid,parent,sites,'), 'unexpected G trace')
        # Cap at the signed TRAIN prefix even if a future downstream ledger
        # appends more records. The remainder is hashed as opaque bytes only.
        rows = islice(rows, MP+6+ORDINARY+PROTECTED)
        for head, count in [('matpes', MP), ('omat24', ORDINARY+PROTECTED)]:
            h = hashlib.sha256()
            i = 0
            with (G/'G'/(head+'.xyz')).open('rb', buffering=1<<20) as src:
                for name, n in ([('matpes', MP)] if head == 'matpes' else [('ordinary', ORDINARY), ('protected', PROTECTED)]):
                    stats = Counter()
                    xyz = directory/(name+'.xyz')
                    index = directory/(name+'.csv')
                    offset = 0
                    # MatPES needs neither a duplicate XYZ nor an OMat index.
                    from contextlib import ExitStack
                    with ExitStack() as stack:
                        if head == 'omat24':
                            out = stack.enter_context(xyz.open('wb', buffering=1<<20))
                            ledger = stack.enter_context(index.open('wb', buffering=1<<20))
                        while stats['frames'] < n:
                            r = dict(zip(columns, next(rows), strict=True))
                            uid = r['uid']
                            if uid in removed:
                                require(head == 'matpes', uid)
                                removed.remove(uid)
                                continue
                            trace = next(idx).rstrip('\n').split(',')
                            sites = int(float(r['sites']))
                            require(trace[:7] == [head, str(i), r['block'], r['frame'], uid, r['parent'], str(sites)]
                                    and r['head'] == head and float(trace[9]) == float(r['weight']), (head, i, uid))
                            data = src.read(int(r['bytes']))
                            require(hashlib.sha256(data).hexdigest() == r['frame_sha256'], (head, i, 'frame drift'))
                            h.update(data)
                            low, high = int(float(r['low_sites'])), int(float(r['high_sites']))
                            if head == 'omat24':
                                static = r['shard'] in sources
                                require(static == (r['block'] != 'random'), ('unknown edition', uid))
                                source = sources[r['shard']]['calc_id'] if static else r['source']
                                require('_'+source+'_' in uid, ('source', uid, source))
                                r.update(frame=i if i < ORDINARY else i+ADD3+ADD5, sites=sites,
                                         edition=241018 if static else 251210, source=source, file=xyz.name,
                                         byte_offset=offset, low_sites=low, high_sites=high, raw_row_sha256='')
                                ledger.write(line(r[k] for k in FIELDS))
                                out.write(data)
                                offset += len(data)
                            stats['frames'] += 1
                            stats['atoms'] += sites
                            stats['low_sites'] += low
                            stats['high_sites'] += high
                            i += 1
                    output['stats'][name] = dict(stats)
                    if head == 'omat24':
                        for path in (xyz, index):
                            output['files'][path.name] = info(path, n)
                    print(name, stats, flush=True)
                require(i == count and not src.read(1) and h.hexdigest() == pins[head]['sha256'], (head, 'digest'))
        require(not removed and not idx.read(1) and next(rows, None) is None, 'incomplete G join')
    save(directory/'base.json', output)


if __name__ == '__main__':
    base()
