#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent selected-row OMat TRAIN spot check, never a full archive pass.

Barroso-Luque et al. arXiv:2410.12771 (CC BY 4.0), 241018 TRAIN. Read
only chosen keys in approved, pinned static members. No 251210 or G raw.
"""
import hashlib
import json
import zlib

import lmdb
import numpy as np
from ase.data import atomic_numbers
from ase.stress import voigt_6_to_full_3x3_stress

from scale_keys import HOME,require,pinned

RAW='loup-f-balance/data/raw/'


def accumulate(samples,r,k,peak):
    # First by release order breaks ties; hashes select controls without RNG.
    # All rows are static, so minimum peak is a low-force endpoint, not MD.
    group=samples.setdefault((r[24],k),{})
    def keep(name,rank):
        if name not in group or rank<group[name][0]:
            group[name]=(rank,r)
    keep('minimum',peak)
    keep('maximum',-peak)
    keep('control',r[23])
    if peak>35:
        keep('downweighted',r[23])
    if peak<.5:
        keep('low',r[23])


def compare(raw,text,r):
    require(hashlib.sha256(raw).hexdigest()==r[23] and hashlib.sha256(text).hexdigest()==r[14],'sample identity')
    original=json.loads(zlib.decompress(raw))
    d=original['data']
    require(d['calc_id']==r[17] and d['task_type']=='Static' and d['sid']==r[3] and
            r[3].startswith(d['parent_id']+'_') and d['parent_id'].partition('_')[0]==r[4] and
            d['parent_prototype_label']==r[6] and original['pbc']==[True]*3,'raw lineage')
    count,header,*atoms=text.decode().splitlines()
    require(int(count)==len(atoms)==int(r[7]) and ' pbc="T T T" source=dft sid='+r[3]+' weight=' in header,'PBC or UID')
    def matrix(key):
        return np.fromstring(header.split(key+'="')[1].split('"')[0],sep=' ').reshape(3,3)
    cell=matrix('Lattice')
    energy=float(header.split(' energy=')[1].split()[0])
    a=[line.split() for line in atoms]
    require([atomic_numbers[row[0]] for row in a]==original['numbers'] and np.array_equal(cell,original['cell']),
            'species/cell')
    values=np.asarray([row[1:] for row in a],float)
    shift=values[:,:3]-original['positions']
    wrapping=np.rint(np.linalg.solve(cell.T,shift.T)).T
    residual=float(np.max(np.abs(shift-wrapping@cell)))
    require(residual<1e-10,'nonperiodic displacement')
    # ASE [xx,yy,zz,yz,xz,xy] -> full Cauchy tensor in eV/A^3. There is
    # neither a sign reversal nor a factor of two for stress off-diagonals.
    require(np.array_equal(values[:,3:],original['forces']) and energy==original['energy'] and
            np.array_equal(matrix('stress'),voigt_6_to_full_3x3_stress(original['stress'])),'raw label drift')
    peak=float(np.linalg.norm(values[:,3:],axis=1).max())
    weight=f'{(35/peak)**1.5 if peak>35 else 1.:.9g}'
    require(weight==r[12]==header.split(' weight=')[1] and abs(peak-float(r[8]))<1e-10,'weight/force peak drift')
    return residual


def raw_checks(samples,release,members):
    require(set(samples)=={(f,k) for f in ('add3.xyz','add5.xyz') for k in (300,500,1000)},'sample completeness')
    stats={}
    checked=set()
    maximum=0.
    for (name,k),group in sorted(samples.items()):
        require({'minimum','maximum','control'}<=group.keys(),'sample range')
        report={}
        with (release/name).open('rb') as f:
            for label,(_,r) in sorted(group.items()):
                report[label]={'frame':int(r[0]),'peak_eVA':float(r[8]),'weight':float(r[12])}
                if r[0] in checked:
                    continue
                shard=r[1].removeprefix(RAW)
                require(r[1]==RAW+shard and members[shard]['sampling_K']==k,'unauthorized raw sample')
                path=HOME/r[1]
                require(path.resolve()==path and path.stat().st_size==members[shard]['bytes'],'raw origin')
                pinned(path,members[shard]['sha256'])
                with lmdb.open(str(path),subdir=False,readonly=True,lock=False,readahead=False) as db,db.begin() as txn:
                    raw=txn.get(r[2].encode())
                require(raw is not None,'missing sample key')
                f.seek(int(r[19]))
                maximum=max(maximum,compare(raw,f.read(int(r[20])),r))
                checked.add(r[0])
        stats[name+':'+str(k)]=report
    return dict(rows=len(checked),max_periodic_residual_A=maximum,groups=stats,
                scope='Static only. Minimum/maximum peak and smallest compressed SHA globally, low (<0.5) and tail (>35) if present, per slice and temperature.')
