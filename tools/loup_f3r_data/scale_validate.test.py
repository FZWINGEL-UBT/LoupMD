#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Deterministic label, periodicity, provenance and geometry corruption controls."""
import hashlib
import json
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scale_validate import addition,unique,sample,body,keys,require


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('unsafe admission in '+fn.__name__)


def main():
    p='agm000000019'
    tag='AB_9_spg3'
    src='rattled-300-subsampled'
    uid=p+'_'+tag+'_1_0_'+src+'_test'
    family='AB_cP2_221_a_b:Cl-Na'
    origin={'data':{'sid':uid,'parent_id':p+'_'+tag,'calc_id':src,'task_type':'Static','parent_prototype_label':family},
            'numbers':[11,17],'cell':[[3,0,0],[0,3,0],[0,0,3]],'pbc':[True]*3,'positions':[[3,0,0],[1,1,1]],
            'energy':-3.5,'forces':[[40,0,0],[-40,0,0]],'stress':[.1,.2,.3,.4,.5,.6]}
    raw=zlib.compress(json.dumps(origin).encode())
    h=lambda x:hashlib.sha256(x).hexdigest()
    weight=f'{(35/40)**1.5:.9g}'
    text=('2\nLattice="3 0 0 0 3 0 0 0 3" Properties=species:S:1:pos:R:3:forces:R:3 energy=-3.5 '
          'stress="0.1 0.6 0.5 0.6 0.2 0.4 0.5 0.4 0.3" pbc="T T T" source=dft sid='+uid+
          ' weight='+weight+'\nNa 0 0 0 40 0 0\nCl 1 1 1 -40 0 0\n').encode()
    row=list(map(str,[0,sample.RAW+'train-X',1,uid,p,'Cl1Na1',family,2,40,3**.5,13.5,1/3,weight,'00'*32,
                      h(text),uid,'',src,241018,0,len(text),0,2,h(raw),'add3.xyz',0,.6]))
    require(sample.compare(raw,text,row)==0,'wrapped position rejected')
    for old,new in ((b'0.6',b'-0.6'),(b'0.4',b'0.5'),(b'1 1 1',b'1 1 2'),(b'Na ',b'K '),
                    (b'-40 ',b'-39 '),(b'-3.5',b'-3.4'),(weight.encode(),b'1')):
        broken=text.replace(old,new)
        changed=row.copy()
        changed[14]=h(broken)
        reject(sample.compare,raw,broken,changed)
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        xyz,trace=Path(temp)/'a.xyz',Path(temp)/'index.csv'
        xyz.write_bytes(text)
        trace.write_text(','.join(row)+'\n')
        mic=body.scan(xyz,trace,0,1,1,[],h(text))
        require(len(mic)==32,'missing signature')
        changed=row.copy()
        changed[5]='Li1Na1'
        trace.write_text(','.join(changed)+'\n')
        reject(body.scan,xyz,trace,0,1,1,[],h(text))
    allowed={p:('Cl1Na1',2,family.split(':')[0],tag)}
    members={'train-X':{'sampling_K':300,'calc_id':src}}
    table=np.zeros(2,dtype=keys.MAP)
    table[1]=(19,2,40)
    args=(members,{'train-X':0},table)
    reject(addition,row,allowed,{'Cl1Na1'},*args)
    for j,value in ((1,'holdout/train-X'),(2,'2x'),(4,'agm000000020'),(5,'Li1Na1'),(6,'AB_oP8'),(7,'4'),
                    (15,'other'),(16,'0'),(17,'aimd'),(18,'251210')):
        changed=row.copy()
        changed[j]=value
        reject(addition,changed,allowed,set(),*args)
    require(addition(row,allowed,set(),*args)==(300,40),'valid interpolation rejected')
    reject(addition,row,allowed,set(),*args)
    ids,geometries=set(),set()
    unique(ids,geometries,uid,'a','b')
    reject(unique,ids,geometries,uid,'c','c')
    reject(unique,ids,geometries,'new','a','c')
    reject(unique,ids,geometries,'new','c','b')
    print('Release lineage, signatures, independent raw E/F/stress, PBC and weight controls passed')


if __name__=='__main__':
    main()
