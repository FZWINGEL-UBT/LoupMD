#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Atomic optional OMat24 TRAIN add-on. Never writes to G or the scale release.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771 (CC BY 4.0).
"""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
import zlib
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np
import orjson
from ase.data import atomic_numbers, covalent_radii

import dynamic as dyn
import dynamic_match as match
import dynamic_qa as qa
from scale_base import HOME, RELEASE, FRAMES, FRAME_PIN, FIELDS, MP, info, digest, pinned, require, save, line

DEST = HOME/'loup-f3r-dynamics-v1'
PRIMARY = 'cf9e3c0c78883fbf68079a4d7107e57500901b1b7148a6bb4cc48c2d79e3c7a4'
CONTACTS = Path(__file__).resolve().parents[1]/'loup_f_gate1/targeted_contacts.cpp'
LINEAGE = 'frame,ticket,relation,serialized_mic_sha256,scf'
LICENSE = 'OMat24 (Barroso-Luque et al., https://arxiv.org/abs/2410.12771), CC BY 4.0; TRAIN subset, positions wrapped, original DFT E/F/S.'


def rare_mask(tmp):
    """Use only the TRAIN prefix, never deserialize an evaluation-containing pickle."""
    global rare, radii
    support = np.zeros(10000, np.int32)
    with pinned(FRAMES, FRAME_PIN).open(newline='') as f:
        rows = csv.reader(f)
        next(rows)
        first = MP + 6
        for i, row in enumerate(islice(rows, first, first + 131072)):
            require(row[0] == 'omat24_million' and int(row[1]) == i and row[2] == 'omat24', 'TRAIN prefix order')
            symbols = re.findall('[A-Z][a-z]?', row[9])
            for a,b in combinations_with_replacement(sorted(atomic_numbers[s] for s in symbols), 2):
                support[100*a+b] += 1
    require(i == 131071, 'incomplete TRAIN prefix')
    rare = (support < 100).astype(np.uint8)
    radii = np.ascontiguousarray(covalent_radii, dtype=np.float64)
    lib = tmp/'contacts.so'
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',CONTACTS,'-o',lib], check=True)
    return dict(contact_code=digest(CONTACTS), support=hashlib.sha256(support).hexdigest(),
                radii=hashlib.sha256(radii).hexdigest(), prefix=131072, threshold=100, ledger=FRAME_PIN)


def load_contacts(lib):
    # Workers exit before unlink, so no mapped .nfs files enter the release.
    global contacts
    contacts = ct.CDLL(str(lib)).contacts
    contacts.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p]*7
    contacts.restype = ct.c_int


def endpoints(z, cell, pos, force):
    # Cordero et al. doi:10.1039/B801115J. Count sites, not contact multiplicity.
    if np.max(np.einsum('ij,ij->i', force, force)) < 25:
        return 0
    # ExtXYZ decode returns a view into an interleaved position/force array.
    force = np.ascontiguousarray(force, dtype=np.float64)
    pairs = (ct.c_int * (120*119//2))()
    counts = (ct.c_int * 3)()
    require(cell.flags.c_contiguous and pos.flags.c_contiguous and force.flags.c_contiguous and
            contacts(len(z), z, cell.ctypes.data, pos.ctypes.data, force.ctypes.data,
                     radii.ctypes.data, rare.ctypes.data, pairs, counts) >= 0, 'contact calculation')
    return counts[2]


def rejoin(r, raw):
    require(hashlib.sha256(raw).hexdigest() == r['raw_row_sha256'], 'raw row SHA')
    blob = zlib.decompress(raw)
    ident = dyn.identity(blob, r['source'])
    require(not isinstance(ident,str) and list(map(str,ident)) == [r[k] for k in dyn.IDENTITY[4:-1]], 'identity drift')
    z = bytes(dyn.lock.array(blob, 'numbers'))
    cell, wrapped, distance, vpa, recip, keys, printed = qa.periodic(blob, z)
    require([k.hex() for k in (*keys,*printed)] == [r[f'{mode}_{kind}_sha256'] for mode in ('raw','serialized')
            for kind in ('mic','xyz','grid')], 'changed geometry')
    record = orjson.loads(blob)
    require(qa.electronic_status(record) == r['scf'] != 'failed' and record['data']['sid'] == r['uid'] and
            dyn.diverse.identify(r['source'],record['data']) == (r['parent'],r['trajectory'],int(r['step'])), 'raw identity')
    if r['edition'] == '251210':
        c, p = dyn.diverse.unpack(record, len(z))
    else:
        c, p = (np.asarray(record[k], dtype=float) for k in ('cell','positions'))
    require(np.array_equal(c,cell), 'cell drift')
    text = qa.prep.serialize(False, record, z, cell, wrapped, r['uid'], float(r['peak_eVA']))
    require(hashlib.sha256(text).hexdigest() == r['frame_sha256'], 'changed serialization')
    n, h, *body = text.splitlines()
    zz, cc, pos, f, e, s = qa.geometry.decode((n,h,body))
    delta = (p-pos) @ np.linalg.inv(cell)
    require(dyn.boundary.identity(h) == (r['uid'],r['parent']) and z == zz and np.array_equal(cc,c) and
            np.array_equal(f,record['forces']) and np.array_equal(s,np.asarray(record['stress'])[[0,5,4,5,1,3,4,3,2]])
            and np.array_equal(pos,wrapped) and np.max(np.abs((delta - np.rint(delta)) @ cell)) < 1e-10
            and e == record['energy'], 'source/serialized EFS or geometry mismatch')
    peak = float(np.linalg.norm(f,axis=1).max())
    weight = f'{min(1.0,(35/peak)**1.5) if peak else 1.0:.9g}'
    require(peak == float(r['peak_eVA']) <= 50 and np.linalg.norm(f.mean(axis=0)) <= .001 and
            -30 <= e/len(z) <= 5 and np.abs(s).max() <= 2 and b' weight='+weight.encode()+b'\n' in text,
            'label or weight check')
    return text, weight, endpoints(z,cell,wrapped,f)


def worker(task):
    name, rows = task
    job = dyn.jobs[name]
    path = pinned(HOME/job['path'], job['sha256'])
    out = []
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
        for r in rows:
            require(int(r['key']) not in job['skip'] and int(r['edition']) == job['edition'] and
                    r['source'] == job['source'] and r['reduced_formula'] not in denied, 'not authorized')
            out.append((r['uid'], rejoin(r, txn.get(r['key'].encode()))))
    return out


def materialize(stage, rows, workers):
    tasks = defaultdict(list)
    for r in rows:
        tasks[r['shard']].append(r)
    bodies = {}
    lib = stage/'contacts.so'
    with get_context('fork').Pool(workers, initializer=load_contacts, initargs=(lib,)) as pool:
        for batch in pool.imap_unordered(worker, tasks.items()):
            bodies.update(batch)
    lib.unlink()
    require(len(bodies) == len(rows), 'incomplete raw join')
    by = defaultdict(Counter)
    forms = defaultdict(set)
    with (stage/'dynamic.xyz').open('xb') as xyz, (stage/'index.csv').open('xb') as ledger, (stage/'lineage.csv').open('x') as meta:
        ledger.write((','.join(FIELDS)+'\n').encode())
        meta.write(LINEAGE+'\n')
        for i,r in enumerate(rows):
            text, weight, hits = bodies.pop(r['uid'])
            meta.write(f"{i},{r['frame']},{r['relation']},{r['serialized_mic_sha256']},{r['scf']}\n")
            fields = dict(r, frame=i, file='dynamic.xyz', shard=dyn.jobs[r['shard']]['path'],
                          byte_offset=xyz.tell(), bytes=len(text), weight=weight)
            ledger.write(line([fields[k] for k in FIELDS]))
            xyz.write(text)
            for k in ('total', r['relation'], r['source'], 'relax' if r['source']=='rattled-relax' else 'thermal'):
                forms[k].add(r['reduced_formula'])
                by[k].update(frames=1, atoms=int(r['sites']), low_sites=int(r['low_sites']), high_sites=int(r['high_sites']),
                             quiet_frames=int(2*int(r['low_sites'])>=int(r['sites'])), rare_endpoints=hits,
                             unknown_scf=int(r['scf']=='unknown'), above64=int(int(r['sites'])>64))
    return {k:dict(stats, formulas=len(forms[k])) for k,stats in by.items()}


def readback(stage, rows):
    with (stage/'dynamic.xyz').open('rb') as body, (stage/'index.csv').open() as idx, (stage/'lineage.csv').open() as lin:
        ledger, lineage = csv.DictReader(idx), csv.reader(lin)
        require(ledger.fieldnames == FIELDS and next(lineage) == LINEAGE.split(','), 'schema drift')
        for i,(r,a,b) in enumerate(zip(rows,ledger,lineage,strict=True)):
            require(b == [str(i),r['frame'],r['relation'],r['serialized_mic_sha256'],r['scf']] and
                    int(a['frame']) == i and a['file'] == 'dynamic.xyz' and a['shard'] == dyn.jobs[r['shard']]['path'] and
                    int(a['byte_offset']) == body.tell() and float(a['weight']) == float(r['weight']) and
                    all(a[k] == r[k] for k in FIELDS if k not in ('frame','shard','file','weight','bytes','byte_offset')),
                    'ledger mismatch')
            text = body.read(int(a['bytes']))
            require(hashlib.sha256(text).hexdigest() == r['frame_sha256'], 'XYZ digest drift on disk')
            size,h,*atoms = text.splitlines()
            z,c,p,*_ = qa.geometry.decode((size,h,atoms))
            require(qa.geometry.geometry(z,c,p)[0][0].hex() == r['serialized_mic_sha256'], 'body geometry drift')
        require(not body.read(1), 'trailing bytes')


def main():
    global denied
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qa_dir', type=Path)
    parser.add_argument('match_dir', type=Path)
    parser.add_argument('match_sha256')
    parser.add_argument('--workers', type=int, default=4, choices=range(1,7))
    args = parser.parse_args()
    os.umask(0o077)
    src, matches = args.qa_dir.resolve(strict=True), args.match_dir.resolve(strict=True)
    require(not DEST.exists() and src.parent == matches.parent == HOME, 'private, fresh destination required')
    m = json.loads(pinned(matches/'match.json',args.match_sha256).read_text())
    report = json.loads(pinned(src/'qa.json',m['qa_sha256']).read_text())
    primary = json.loads(pinned(RELEASE/'manifest.json',PRIMARY).read_text())
    require(primary['files']['index.csv']['sha256'] == m['index_sha256'] and primary['draw_sha256'] == m['draw_sha256']
            and primary['overlay_sha256'] == m['overlay_sha256'] and primary['boundary_sha256'] == report['boundary_sha256']
            and primary['frames_sha256'] == report['frames_sha256'], 'incompatible primary TRAIN reference')
    pinned(RELEASE/'index.csv',m['index_sha256'])
    require(m['script_sha256'] == digest(Path(match.__file__)) and report['script_sha256'] == digest(Path(qa.__file__)) and
            report['metadata_script_sha256'] == digest(Path(dyn.__file__)) and m['overlay_sha256']==report['overlay_sha256'],
            'incompatible QA provenance')
    skipped,_ = dyn.setup(report['boundary_sha256'])
    require(skipped == report['skipped'] and len(dyn.jobs)==report['members'], 'whitelist changed')
    denied = qa.load_overlay(report['overlay_sha256'])
    dyn.diverse.np = np
    pinned(Path('tmp/geometry.so'),report['geometry_sha256'])
    import geometry, prepare
    qa.geometry,qa.prep = geometry,prepare
    qa.excluded = set(map(bytes.fromhex,dyn.partition.hard['mic']))
    with pinned(matches/'aliases.csv',m['aliases_sha256']).open() as f:
        aliases = {r['parent'] for r in csv.DictReader(f)}
    with pinned(src/'tickets.csv',report['tickets_sha256']).open() as f:
        rows = [r for r in csv.DictReader(f) if r['parent'] not in aliases]
    n = len(rows)
    require(len(aliases) == m['aliases'] and n == report['ticket_count']-len(aliases) > 0 and
            all(len({r[k] for r in rows})==n for k in ('uid','parent','trajectory','raw_mic_sha256','frame_sha256')),
            'duplicate or missing candidates')
    with TemporaryDirectory(dir=HOME, prefix='.loup-f3r-dynamics-') as tmp:
        stage = Path(tmp)
        rare_info = rare_mask(stage)
        print('Rejoining',n,'approved TRAIN candidates',flush=True)
        groups = materialize(stage,rows,args.workers)
        readback(stage,rows)
        meta = dict(scope='Optional OMat24 TRAIN add-on; not part of M3/M5. Independent guard and native checks required.',
                    license=LICENSE, frames=n, trajectories=n, parents=n, files={name:info(stage/name,n)
                    for name in ('dynamic.xyz','index.csv','lineage.csv')}, groups=groups, rare=rare_info,
                    script_sha256=digest(Path(__file__)), boundary_sha256=report['boundary_sha256'],
                    overlay_sha256=report['overlay_sha256'], qa_sha256=m['qa_sha256'], match_sha256=args.match_sha256,
                    scale_index_sha256=m['index_sha256'], tickets_sha256=report['tickets_sha256'],
                    primary_manifest_sha256=PRIMARY,
                    workers=args.workers, source_rejoins=n, readbacks=n)
        save(stage/'release.json',meta)
        for file in stage.iterdir():
            file.chmod(0o400)
        stage.rename(DEST)
        DEST.chmod(0o500)
    print(digest(DEST/'release.json'),'release.json',groups['total'],flush=True)


if __name__ == '__main__':
    main()
