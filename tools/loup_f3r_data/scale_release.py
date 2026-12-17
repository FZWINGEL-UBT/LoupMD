#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Merge the signed selections in parent-round order. Linux workstation CPU.

From this checkout, on the pinned prepare_million.py stack, set HOME to the
workstation home, TMPDIR to its private loup-f3r-scale-work-v1 subdirectory,
CUDA_VISIBLE_DEVICES empty, BLAS and OMP threads to one. Create that workspace
mode 0700. Run the scripts in this directory with `python -B`, in order:

  scale_base.py
  scale_scan.py BOUNDARY_SHA256 --workers 16
  scale_draw.py OVERLAY_SHA256
  scale_project.py OVERLAY_SHA256
  scale_materialize.py BOUNDARY_SHA256 --workers 16
  scale_release.py OVERLAY_SHA256

The scan and materializer can run --pilot 2 before the full pass; both resume
by per-member digest. M3 omits add5.xyz in the OMat stream, not the protected
suffix. Both tiers use unchanged G MatPES. A separate independent audit is
required before training. No DEV labels, predictions or novelty tickets enter
this draw. OMat24: Barroso-Luque et al. arXiv:2410.12771 (CC BY 4.0).
"""
import argparse
import bisect
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import scale_base as base
import scale_draw as draw
import scale_materialize as material
import scale_scan as scan
from scale_base import (ADD3, ADD5, FIELDS, G, MP, ORDINARY, PROTECTED, WORK, RELEASE,
                        digest, pinned, require, save, info)

N = ORDINARY+ADD3+ADD5+PROTECTED
XYZ = {'ordinary.xyz':ORDINARY,'add3.xyz':ADD3,'add5.xyz':ADD5,'protected.xyz':PROTECTED}


def load_part(job):
    contract,j,pin = job
    path = material.PARTS/f'{int(j):04d}.json'
    meta = json.loads(pinned(path,pin).read_text())
    require(meta['contract'] == contract, f'part contract {j}')
    spans = np.fromfile(pinned(path.with_suffix('.idx'),meta['index_sha256']),dtype=material.SPAN)
    payload = path.with_suffix('.bin').read_bytes()
    require(len(spans) == meta['frames'] and spans[0]['start'] == 0 and spans[-1]['end'] == len(payload)
            and np.array_equal(spans['end'][:-1],spans['start'][1:])
            and hashlib.sha256(payload).hexdigest() == meta['sha256'], f'corrupt shard {j}')
    return int(j),spans,payload


def assemble(stage,parts,selected):
    # Sequential NFS reads; random access only in RAM, not millions of seeks.
    spans = np.zeros((ADD3+ADD5,5),dtype='<u4')
    payloads = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = ((parts['contract'],j,pin) for j,pin in parts['receipts'].items())
        for j,index,data in pool.map(load_part,jobs):
            slots = index['slot']
            require(np.all(selected['shard'][slots] == j), ('wrong shard',j))
            spans[slots,0] = j
            for i,k in enumerate(('start','middle','body','end'),1):
                spans[slots,i] = index[k]
            payloads[j] = data
    require(np.all(spans[:,4] > spans[:,3]), 'unassigned slot')
    print('Loaded',len(payloads),'rejoined parts',flush=True)
    with (stage/'index.csv').open('xb',buffering=4<<20) as ledger:
        ledger.write((','.join(FIELDS)+'\n').encode())
        for name,n in XYZ.items():
            file = stage/name
            if name in ('ordinary.xyz','protected.xyz'):
                # Hard link the byte-identical slices in this private workspace;
                # the original frozen G file is never modified or chmod'ed.
                src_slice = WORK/'base'/name
                require(src_slice.stat().st_nlink == 1, 'unexpected link to staging slice')
                # A failed rename may have left this private slice sealed.
                # NFS with UID remapping requires write access to link it.
                src_slice.chmod(0o600)
                os.link(src_slice,file)
                with (WORK/'base'/file.with_suffix('.csv').name).open('rb') as src:
                    shutil.copyfileobj(src,ledger,4<<20)
                continue
            first = 0 if name == 'add3.xyz' else ADD3
            offset = 0
            with file.open('xb',buffering=4<<20) as xyz:
                for block in range(first,first+n,16384):
                    for j,a,b,c,d in spans[block:min(block+16384,first+n)].tolist():
                        payload = payloads[j]
                        xyz.write(memoryview(payload)[c:d])
                        ledger.write(payload[a:b]+str(offset).encode()+payload[b:c])
                        offset += d-c
            print('Wrote',name,n,offset,flush=True)


def check(stage,manifest,selected):
    # Independently walk the emitted order, shard identities, offsets, bytes
    # and frame hashes. No selected row can migrate between tiers or heads.
    counts = defaultdict(Counter)
    source = defaultdict(Counter)
    seen_forms = set()
    parent_counts = Counter()
    m3_skip = Counter()
    g_hash = hashlib.sha256()
    peaks = [.5,2.,5.,10.,35.]
    names = sorted(base.members())
    with (stage/'index.csv').open('rb',buffering=4<<20) as fp:
        require(next(fp) == (','.join(FIELDS)+'\n').encode(), 'index header')
        i = 0
        for name,n in XYZ.items():
            extra = name.startswith('add')
            filename = name.encode()
            total = counts[name]
            h = hashlib.sha256()
            with (stage/name).open('rb',buffering=4<<20) as f:
                offset = 0
                for _ in range(n):
                    row = next(fp).rstrip(b'\n').split(b',')
                    require(len(row) == len(FIELDS) and int(row[0]) == i and row[24] == filename
                            and int(row[19]) == offset, ('index',i))
                    body = f.read(int(row[20]))
                    require(len(body) == int(row[20]) and hashlib.sha256(body).digest() == bytes.fromhex(row[14].decode()),
                            ('frame SHA',i))
                    h.update(body)
                    offset += len(body)
                    sites = int(row[7])
                    if extra:
                        t = selected[i-ORDINARY]
                        require(sites == t['sites'] and int(row[4][3:]) == t['pid'] and int(row[2]) == t['key']
                                and row[1].rsplit(b'/',1)[-1].decode() == names[t['shard']]
                                and hashlib.sha256(row[3]).digest() == t['uid'].tobytes()
                                and bytes.fromhex(row[13].decode()) == t['mic'].tobytes()
                                and row[3] == row[15] and len(row[23]) == 64, ('ticket',i))
                    else:
                        g_hash.update(body)
                    parent_counts[row[4]] += 1
                    if name == 'add5.xyz':
                        m3_skip[row[4]] += 1
                    seen_forms.add(row[5])
                    total['frames'] += 1
                    total['atoms'] += sites
                    total['low_sites'] += int(row[21])
                    total['high_sites'] += int(row[22])
                    total['nonunit_weight'] += int(float(row[12]) != 1.)
                    total['peak_bin_'+str(bisect.bisect_right(peaks,float(row[8])))] += 1
                    source[name][row[17].decode()] += 1
                    i += 1
                require(not f.read(1), ('trailing XYZ',name))
            manifest['files'][name] = dict(frames=n,bytes=offset,sha256=h.hexdigest())
            print('Verified',name,dict(total),flush=True)
        require(i == N and not fp.read(1), 'trailing index')
    require(g_hash.hexdigest() == manifest['G']['omat24']['sha256'], 'G order/bytes')
    manifest['files']['index.csv'] = info(stage/'index.csv',N)
    manifest.update(peak_bin_edges_eVA=peaks,source_frames=source,blocks=counts,
                    omat_parents=len(parent_counts),omat_formulas=len(seen_forms))
    for tier,number in [('3M',ADD3),('5M',ADD3+ADD5)]:
        order = [k for k in XYZ if tier == '5M' or k != 'add5.xyz']
        all_counts = Counter(manifest['G']['stats']['matpes'])
        for k in order:
            all_counts.update(counts[k])
        totals = {k:all_counts[k] for k in ('frames','atoms','low_sites','high_sites')}
        require(totals['frames'] == int(tier[0])*1000000, tier)
        actual = sum(counts[k]['atoms'] for k in order if k.startswith('add'))
        require(actual == manifest['draw']['M'+tier[0]]['atoms'], 'atom count drift')
        doses = Counter(n-(m3_skip[p] if tier == '3M' else 0) for p,n in parent_counts.items())
        require(0 not in doses and sum(k*v for k,v in doses.items()) == totals['frames']-MP, 'parent doses')
        manifest['tiers'][tier] = dict(additions=number,new_formulas=0,new_parents=0,omat_order=order,
                                       omat_parent_doses=doses,**totals)


def release(overlay):
    os.umask(0o077)
    require(__debug__ and WORK.resolve() == WORK and not RELEASE.exists(), 'need unpublished release')
    parts = json.loads((material.PARTS/'parts.json').read_text())
    config = parts['config']
    guard = config['boundary']
    g = json.loads((WORK/'base/base.json').read_text())
    pinned(G/'curation.json',base.G_PIN)
    require(g['curation'] == base.G_PIN and g['script'] == digest(Path(base.__file__)), 'base drift')
    for name,pin in g['files'].items():
        pinned(WORK/'base'/name,pin['sha256'])
    selection = json.loads(pinned(WORK/'draw.json',config['draw']).read_text())
    selected = np.fromfile(pinned(WORK/'selected.bin',selection['selected']),dtype=scan.DTYPE)
    inventory = json.loads(pinned(scan.SCAN/'inventory.json',selection['inventory']).read_text())
    projection = json.loads((WORK/'prospective.json').read_text())
    require(config['code'] == digest(Path(material.__file__)) and selection['script'] == digest(Path(draw.__file__))
            and guard == inventory['config']['boundary'] == projection['boundary_sha256']
            and overlay == selection['overlay']['sha256'] == projection['overlay_sha256']
            and selection['inventory'] == projection['inventory'], 'mixed protocols')
    draw.overlay(guard,overlay)
    supplemental = json.loads(pinned(base.HOME/'loup-f3r-scale-overlay-v1/manifest.json',overlay).read_text())
    require(supplemental['denied_static_authorizations'] == selection['overlay']['blocked_parents']
            and supplemental['G_sha256'] == base.G_PIN, 'overlay parent closure')
    code = dict(inventory['config']['code'])
    for module in ('base','scan','draw','project','materialize','release'):
        path = Path(__file__).with_name('scale_'+module+'.py')
        code[path.name] = digest(path)
    manifest = dict(protocol='F3R-scale-v1 static G parent rounds',G_sha256=base.G_PIN,boundary_sha256=guard,
                    overlay_sha256=overlay,frames_sha256=base.FRAME_PIN,members_sha256=base.MEMBER_PIN,
                    public_formula_coverage=supplemental,
                    files={},tiers={},G=g,draw=selection,draw_sha256=config['draw'],code=code,
                    scan=dict(counts=inventory['counts'],config=inventory['config'],allowed=inventory['allowed']),
                    parts_sha256=digest(material.PARTS/'parts.json'),prospective_metadata_only=projection,
                    scope='Same-parent static 241018 TRAIN densification. Additive benchmark exclusions are for additions '
                          'only; G retains historical overlaps. All listed benchmark IDs vetoed; one residual formula '
                          'unresolved (agm002135948). No novelty or benchmark disjointness claim.',
                    license='OMat24 CC BY 4.0, Barroso-Luque et al. arXiv:2410.12771; unchanged MatPES PBE BSD-3-Clause')
    # Moving a sealed directory between parents would require updating its
    # '..' link (denied by NFS for mode 0500). Rename a sealed sibling.
    with TemporaryDirectory(prefix='.loup-f3r-scale-',dir=RELEASE.parent) as tmp:
        stage = Path(tmp)
        stage.chmod(0o700)
        (stage/'matpes.xyz').symlink_to(G/'G/matpes.xyz')
        mp = info(stage/'matpes.xyz',MP)
        require(all(g['matpes'][key] == value for key,value in mp.items()), 'MatPES drift')
        manifest['files']['matpes.xyz'] = mp
        assemble(stage,parts,selected)
        check(stage,manifest,selected)
        save(stage/'manifest.json',manifest)
        sha = digest(stage/'manifest.json')
        (stage/'manifest.sha256').write_text(sha+'  manifest.json\n')
        for file in stage.iterdir():
            if not file.is_symlink():
                file.chmod(0o400)
        stage.chmod(0o500)
        require(not RELEASE.exists(), 'publication race')
        stage.rename(RELEASE)
        print('Published',RELEASE,sha,manifest['tiers'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay_sha256')
    release(parser.parse_args().overlay_sha256)
