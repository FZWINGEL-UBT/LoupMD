#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Read-only TRAIN sensitivity indices and raw MatPES PBE near-pair provenance.

Kaplan et al. arXiv:2503.04070, v2025.3 (BSD-3-Clause). No external fetch,
locked files or predictions. No XYZ outputs. Run after integrity.py.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from integrity import DOC, HEADS, N, PLAN, TRAIN, be, digest, identity, load_csv, million, require, training_blocks
from release_slice import blocks

RECEIPT = 'dca5b3e050caed3db3a2c0cde1846daa8f7f710a24ca748dff60ff2dad256650'
PEAK = [.5,1,5,10,35,50]


def panels(cache):
    blind = be.table(DOC,'long120_blind.csv')
    names = {f'dev_{h}':{r['reduced_formula'] for r in blind if r['head']==h} for h in HEADS}
    for h,(name,sha) in zip(HEADS,PLAN['validation'].items(),strict=True):
        million.require_hash(cache/name,sha)
        names['valid_'+h] = {identity(raw)[2] for raw in blocks(cache/name)}
    bits = defaultdict(int)
    for i,forms in enumerate(names.values()):
        for form in forms:
            bits[form] |= 1<<i
    return names,bits


def select_links(index):
    severe,near = [],[]
    wanted = set()
    for r in load_csv(index/'links.csv'):
        a,b = [(r['block_'+k],int(r['frame_'+k])) for k in ('a','b')]
        if a[0] not in TRAIN:
            a,b = b,a
        require(r['class']=='near' and a[0]=='bp100', 'unexpected link class')
        if b[0] not in TRAIN:
            near.append((a,b,r))
            wanted.add(a)
        elif abs(float(r['residual']))>.1:
            severe.append((a,b,r))
            wanted.update((a,b))
    require(len(severe)==len(near)==6,'unexpected panel or work residual cohort')
    return severe,near,wanted


def index_rows(index,expected,bits,wanted):
    # The original receipt already checks all UID and parent intersections.
    # Reconstruct the formula intersection for each head from identity only.
    ranges = {}
    start = 0
    for k,b in zip(TRAIN,training_blocks(),strict=True):
        ranges[k] = (start,start+b['frames'])
        start += b['frames']
    require(start==N, 'changed population')
    parent_ids = {}
    parent = np.empty(N,np.int32)
    stats = np.empty((N,6))
    mask = np.empty(N,np.uint8)
    formulas = [defaultdict(set) for _ in HEADS]
    selected = {}
    h = hashlib.sha256()
    with (index/'frames.csv').open('rb',buffering=1<<20) as f:
        def lines():
            for raw in f:
                h.update(raw)
                yield raw.decode()
        rows = csv.reader(lines())
        fields = next(rows)
        columns = [fields.index(k) for k in ('sites','low_sites','high_sites','peak_eVA','force_rms_eVA','drift_eVA')]
        for i,row in enumerate(rows):
            block = row[0]
            frame = int(row[1])
            lo,hi = ranges[block]
            require(lo+frame==i<hi,'frame order')
            if (block,frame) in wanted:
                selected[block,frame]=dict(zip(fields,row,strict=True))
            parent[i] = parent_ids.setdefault((row[2],row[8]),len(parent_ids))
            stats[i] = [row[j] for j in columns]
            form = row[9]
            mask[i] = bits.get(form,0)
            if mask[i]:
                formulas[HEADS.index(row[2])][int(mask[i])].add(form)
    require(i+1==N and h.hexdigest()==expected and selected.keys()==wanted,'frame index mismatch')
    return ranges,parent,stats,mask,formulas,selected


def population(stats,parent,idx):
    sites,low,high,peak,force,drift = stats[idx].T
    total = int(sites.sum())
    squared = float(np.sum(3*sites*force**2))
    translation = float(np.sum(sites*drift**2))
    return dict(frames=len(sites),parents=len(np.unique(parent[idx])),atoms=total,
                site_bins=[int(low.sum()),int(total-low.sum()-high.sum()),int(high.sum())],
                frame_peak_bins=np.bincount(np.searchsorted(PEAK,peak,side='right'),minlength=len(PEAK)+1).tolist(),
                F2=squared,translation_F2=translation,projected_F2=squared-translation)


def preview(cache,index,prior,work,wanted,near):
    names,bits = panels(cache)
    ranges,parent,stats,direct,formulas,items = index_rows(index,prior['sha256']['frames.csv'],bits,wanted)
    closure = np.zeros(parent.max()+1,np.uint8)
    np.bitwise_or.at(closure,parent,direct)
    mask = closure[parent]
    # A separate, narrow guard closes only the six confirmed geometric links.
    for (name,frame),(panel,_),_row in near:
        p = parent[ranges[name][0]+frame]
        closure[p] |= 16 if panel.startswith('dev_') else 32
    broad = closure[parent]
    with (work/'guard.csv').open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['block','frame','formula_mask','parent_mask','near_parent_mask'])
        for name,(lo,hi) in ranges.items():
            for frame in np.flatnonzero(broad[lo:hi]):
                i=lo+frame
                w.writerow([name,frame,direct[i],mask[i],broad[i]>>4])
    groups = {**ranges,'matpes':ranges['bp100'],'omat24':(ranges['bp100'][1],N),'all':(0,N)}
    criteria = {name:1<<i for i,name in enumerate(names)} | {'DEV':3,'VALID':12,'either':15,
                                                            'near_DEV':16,'near_VALID':32,'near_either':48}
    guard = {}
    for group,(lo,hi) in groups.items():
        details = {'population':population(stats,parent,slice(lo,hi))}
        for key,bit in criteria.items():
            idx = np.flatnonzero(broad[lo:hi]&bit)+lo
            c = population(stats,parent,idx)
            c['frame_share'] = len(idx)/(hi-lo)
            if bit<=15:
                c['direct_rows'] = int(np.count_nonzero(direct[lo:hi]&bit))
                if group in (*HEADS,'all'):
                    c['matched_formulas'] = len(set().union(*(v for h,t in zip(HEADS,formulas,strict=True)
                        if group in ('all',h) for k,v in t.items() if k&bit)))
            details[key] = c
        guard[group] = details
    require(guard['all']['DEV']['matched_formulas']==281 and guard['all']['VALID']['matched_formulas']==274,
            'different reference panels')
    return items,dict(groups=guard,site_bin_lower_bounds=[0,.5,5],frame_peak_bin_lower_bounds=[0,*PEAK],
                      panels={name:len(forms) for name,forms in names.items()},criteria=criteria,
                      guard_sha256=digest(work/'guard.csv'))


def raw_train(cache,selected):
    path = cache/'loup-f-qualify/Prototype/train.parquet'
    source = json.loads(million.load('million_sources.json',million.SOURCE_SHA256))['matpes']
    million.require_hash(path,source['sha256'])
    file = pq.ParquetFile(path)
    info = json.loads(file.schema_arrow.metadata[b'matpes'])
    require(info['functional']=='PBE' and info['version']=='2025.3','raw functional mismatch')
    keys = {int(r['key']):k for k,r in selected.items()}
    rows = {}
    columns = 'matpes_id functional mp_id species lattice pbc positions forces energy stress magmoms bandgap formation_energy_per_atom cohesive_energy_per_atom provenance'.split()
    start = 0
    for i in range(file.num_row_groups):
        stop = start+file.metadata.row_group(i).num_rows
        subset = sorted(k for k in keys if start<=k<stop)
        if subset:
            table = file.read_row_group(i,columns=columns,use_threads=False)
            for k,raw in zip(subset,table.take([k-start for k in subset]).to_pylist(),strict=True):
                rows[keys[k]]=raw
        start=stop
    require(rows.keys()==selected.keys(),'missing TRAIN record')
    # Only reopen the small set of TRAIN byte ranges signed by the full audit.
    with (cache/training_blocks()[0]['xyz']['path']).open('rb') as f:
        for k,r in selected.items():
            row = rows[k]
            f.seek(int(r['byte_offset']))
            raw = f.read(int(r['bytes']))
            require(hashlib.sha256(raw).hexdigest()==r['frame_sha256'] and r['shard']=='train.parquet',k)
            require(row['matpes_id']==r['uid'] and row['mp_id']==r['parent'] and row['functional']=='PBE'
                    and row['pbc']==[True]*3,k)
            n,header,*atoms = raw.decode().splitlines()
            fields = [a.split() for a in atoms]
            require(int(n)==len(atoms) and [a[0] for a in fields]==row['species'],k)
            a = np.array([a[1:] for a in fields],float)
            cell,stress = [np.fromstring(re.search(name+'="([^"]+)"',header)[1],sep=' ') for name in ('Lattice','stress')]
            e = float(re.search(' energy=([^ ]+)',header)[1])
            require(np.array_equal(cell,row['lattice']) and row['energy']==e,k)
            require(np.array_equal(stress,[float(f'{v*(-.1/160.2176634):.10g}') for v in row['stress']]),k)
            cell = cell.reshape(3,3)
            d = (a[:,:3]-row['positions'])@np.linalg.inv(cell)
            dx = float(np.max(np.abs((d-np.rint(d))@cell)))
            df = float(np.max(np.abs(a[:,3:]-row['forces'])))
            require(max(dx,df)<=5.001e-9,(k,dx,df))
            row['position_error']=dx
            row['force_error']=df
    return rows,dict(sha256=source['sha256'],schema=info,checked=len(rows),
                     max_xyz_abs_A=max(r['position_error'] for r in rows.values()),
                     max_force_abs_eVA=max(r['force_error'] for r in rows.values()))


def spin(row):
    values = np.asarray(row['magmoms'],float)
    require(values.shape==(len(row['species']),) and np.isfinite(values).all(),'missing magnetic moments')
    return values


def record(k,r,raw):
    m = spin(raw)
    return dict(block=k[0],frame=k[1],key=int(r['key']),uid=r['uid'],parent=r['parent'],formula=r['reduced_formula'],
                source=r['source'],provenance=raw['provenance'],bandgap=raw['bandgap'],mean_spin=float(m.mean()),
                mean_abs_spin=float(np.abs(m).mean()),peak_eVA=float(r['peak_eVA']),energy_eV_per_atom=float(r['energy_eV_per_atom']),
                max_abs_stress_eVA3=float(r['max_abs_stress_eVA3']))


def comparison(a,b,r,items,raw):
    x,y = raw[a],raw[b]
    def moment(row,sign):
        return np.array([v for _,v in sorted(zip(row['species'],sign*spin(row),strict=True))])
    # Lower bound over all species permutations and global spin reversal. A
    # small bound is not proof of equal magnetic order on corresponding sites.
    floor = min(float(np.mean((moment(x,1)-moment(y,s))**2)**.5) for s in (-1,1))
    delta = {key:y[key]-x[key] if x[key] is not None and y[key] is not None else None
             for key in ('formation_energy_per_atom','cohesive_energy_per_atom')}
    return dict(a=record(a,items[a],x),b=record(b,items[b],y),spin_RMS_lower_bound=floor,delta=delta,
                **{k:float(r[k]) for k in ('rms_A','peak_A','strain','dE','dF','dS','force_work','stress_work','residual')})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    cache = Path('/mnt/homes/zwingel')
    index = cache/'loup-f3r-integrity/v1'
    out = args.out.resolve()
    require(out.parent==index.parent and not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')=='',
            'fresh CPU output under loup-f3r-integrity required')
    million.require_hash(index/'integrity.json',RECEIPT)
    prior = json.loads((index/'integrity.json').read_text())
    million.require_hash(index/'links.csv',prior['sha256']['links.csv'])
    severe,near,wanted = select_links(index)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)/'release'
        work.mkdir()
        items,guard = preview(cache,index,prior,work,wanted,near)
        rows,proof = raw_train(cache,{k:items[k] for a,b,_ in severe for k in (a,b)})
        contrasts = [comparison(a,b,r,items,rows) for a,b,r in severe]
        adjacent = [dict(block=a[0],frame=a[1],uid=items[a]['uid'],formula=items[a]['reduced_formula'],
                         panel=b[0],panel_frame=b[1],rms_A=float(r['rms_A'])) for a,b,r in near]
        result = dict(protocol='F3R-integrity-guard-1',integrity=RECEIPT,source=digest(Path(__file__)),host=platform.node(),
                      python=platform.python_version(),pyarrow=pa.__version__,numpy=np.__version__,
                      guard=guard,raw_matpes=proof,contrasts=contrasts,adjacent=adjacent)
        path = work/'integrity.guard.json'
        path.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
        sha = digest(path)
        (work/'integrity.guard.sha256').write_text(sha+'  integrity.guard.json\n')
        work.rename(out)
        print(sha)


if __name__=='__main__':
    main()
