#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Rejoin selected tickets to signed LMDB bytes, not a screening cache.

The uncorrected OMat24 DFT energy, force vectors and ASE stress at original
precision are immutable. Only position wrapping and the G weight rule apply.
Barroso-Luque et al. arXiv:2410.12771 (CC BY 4.0), 241018 TRAIN only.
"""
import argparse
import hashlib
import json
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import scale_scan as scan
import scale_draw
from scale_base import HOME, WORK, RAW, ADD3, ADD5, ORDINARY, line, pinned, require, save, digest

PARTS = WORK/'parts'
# Each contiguous part has (ledger prefix, ledger suffix, XYZ) per row.
# Offsets in the final XYZ are assigned only when merging parent rounds.
SPAN = np.dtype([('slot','<u4'),('start','<u4'),('middle','<u4'),('body','<u4'),('end','<u4')])


def fidelity(text,uid,z,r,c):
    n,header,*atoms = text.splitlines()
    zz,cc,pos,forces,e,stress = scan.geom.decode((n,header,atoms))
    require(scan.boundary.identity(header) == (uid,uid.partition('_')[0]) and zz == z and np.array_equal(c,cc)
            and np.array_equal(r['forces'],forces) and r['energy'] == e
            and np.array_equal(np.asarray(r['stress'])[[0,5,4,5,1,3,4,3,2]],stress), ('E/F/S',uid))
    shift = (pos-r['positions']) @ np.linalg.inv(c)
    require(np.max(np.abs((shift-np.rint(shift)) @ c)) < 1e-10, ('geometry',uid))


def convert(ticket,slot,name,source,raw):
    blob = zlib.decompress(raw)
    uid = scan.lock.field(blob,'sid')
    parent = uid.partition('_')[0]
    key = int(ticket['key'])
    require(parent == f"agm{int(ticket['pid']):09d}" and key not in scan.old_keys.get(name,())
            and uid not in scan.old_ids and hashlib.sha256(uid.encode()).digest() == ticket['uid'].tobytes(),
            ('identity',name,key))
    meta = scan.metadata(blob,uid,parent,source)
    require(not isinstance(meta,str), (name,key,meta))
    z,form,family,stem,tag = meta
    require(len(z) == ticket['sites'] and allowed.get(parent) == (form,len(z),stem,tag)
            and form not in denied_forms, ('lineage',uid))
    result = scan.quality(blob,uid,source,z,family)
    require(not isinstance(result,str), (name,key,'quality'))
    keys,r,c,wrapped,peak,distance,vpa,recip,norm2,drift,maxstress = result
    require(keys == tuple(ticket[k].tobytes() for k in ('mic','xyz','grid')), ('MIC',uid))
    text = scan.prep.serialize(False,r,z,c,wrapped,uid,peak)
    fidelity(text,uid,z,r,c)
    weight = f'{min(1.0,(35/peak)**1.5) if peak else 1.0:.9g}'
    require(b' weight='+weight.encode()+b'\n' in text, ('weight',uid))
    low,high = int((norm2 < .25).sum()),int((norm2 >= 25).sum())
    file = 'add3.xyz' if slot < ADD3 else 'add5.xyz'
    row = line([ORDINARY+slot, (RAW/name).relative_to(HOME), key,uid,parent,form,family,len(z),peak,distance,
                vpa,recip,weight,keys[0].hex(),hashlib.sha256(text).hexdigest(),uid,'',source,241018,'@',len(text),
                low,high,hashlib.sha256(raw).hexdigest(),file,drift,maxstress])
    left,separator,right = row.partition(b',@,')
    require(separator, 'missing file-relative offset')
    return left+b',', b','+right, text


def emit(j):
    name = scan.names[j]
    pin = scan.sources[name]
    pack = PARTS/f'{j:04d}.bin'
    receipt,offsets = pack.with_suffix('.json'),pack.with_suffix('.idx')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        require(saved['contract'] == contract and saved['member'] == name, 'incompatible materialization')
        pinned(pack,saved['sha256'])
        pinned(offsets,saved['index_sha256'])
        return saved['frames']
    slots = order[starts[j]:starts[j+1]]
    spans = np.empty(len(slots),dtype=SPAN)
    with scan.lock.database(pinned(RAW/name,pin['sha256'])) as env, env.begin() as txn, pack.open('wb',buffering=1<<20) as f:
        for i,k in enumerate(slots):
            ticket = selected[k]
            raw = txn.get(str(ticket['key']).encode())
            require(raw is not None, (name,k))
            left,right,text = convert(ticket,int(k),name,pin['calc_id'],raw)
            start = f.tell()
            f.write(left)
            f.write(right)
            f.write(text)
            spans[i] = (k,start,start+len(left),start+len(left)+len(right),f.tell())
    spans.tofile(offsets)
    save(receipt,dict(contract=contract,member=name,frames=len(slots),sha256=digest(pack),index_sha256=digest(offsets)))
    return len(slots)


def run(sha,workers,pilot):
    global allowed, selected, order, starts, contract, denied_forms
    scan.init()
    draw = json.loads((WORK/'draw.json').read_text())
    inventory = json.loads(pinned(scan.SCAN/'inventory.json',draw['inventory']).read_text())
    require(inventory['contract'] == draw['contract'] and inventory['config']['boundary'] == sha
            and inventory['config']['code'] == scan.provenance, 'incompatible scan')
    require(draw['script'] == digest(Path(scale_draw.__file__)), 'draw protocol drift')
    denied_forms = scale_draw.overlay(sha,draw['overlay']['sha256'])
    selected = np.fromfile(pinned(WORK/'selected.bin',draw['selected']),dtype=scan.DTYPE)
    require(len(selected) == ADD3+ADD5, 'wrong selection')
    allowed = scan.authorization(sha)
    scan.originals()
    order = np.argsort(selected['shard'],kind='stable')
    starts = np.searchsorted(selected['shard'][order],np.arange(len(scan.names)+1))
    jobs = np.flatnonzero(np.diff(starts)).tolist()
    PARTS.mkdir(exist_ok=True)
    config = dict(draw=digest(WORK/'draw.json'),code=digest(Path(__file__)),boundary=sha)
    contract = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    print('Materialization',contract,len(jobs),'shards',flush=True)
    total = 0
    with get_context('fork').Pool(workers) as pool:
        for i,n in enumerate(pool.imap(emit,jobs[:pilot]),1):
            total += n
            if i%100 == 0 or i in (4,16,40):
                print(i,total,flush=True)
    print('Verified',total,flush=True)
    if not pilot:
        require(total == ADD3+ADD5, 'materialization incomplete')
        save(PARTS/'parts.json',dict(contract=contract,config=config,
              receipts={str(j):digest(PARTS/f'{j:04d}.json') for j in jobs}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('boundary_sha256')
    p.add_argument('--workers',type=int,choices=range(1,21),default=16)
    p.add_argument('--pilot',type=int,choices=range(1,33))
    a = p.parse_args()
    run(a.boundary_sha256,a.workers,a.pilot)
