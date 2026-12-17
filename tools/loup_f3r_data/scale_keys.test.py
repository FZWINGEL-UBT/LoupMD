#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Corrupt-key, changed lineage and novel coverage gates. No archive access."""
import numpy as np
from scale_keys import MAP,slot,claim,b,require


def reject(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('unsafe admission: '+str(args[1:]))


def main():
    ids={'train-A':0,'train-B':1}
    for name,key in [('validation','1'),('train-A','-1'),('train-A','01'),('train-A','10000')]:
        reject(slot,ids,name,key)
    table=np.zeros(2,dtype=MAP)
    table[1]=(19,4,20.)
    reject(claim,table,0,19,4,20.)
    reject(claim,table,1,18,4,20.)
    reject(claim,table,1,19,5,20.)
    reject(claim,table,1,19,4,21.)
    claim(table,slot(ids,'train-A','1'),19,4,20.)
    reject(claim,table,1,19,4,20.)
    require(slot(ids,'train-B','1')!=1,'shard alias')
    p=b.Prospective.__new__(b.Prospective)
    p.hard={k:set() for k in ('parents','forms','stems','uids','trajectories','unknown_shapes','g_shapes')}
    p.blocked_stems=set()
    p.blocked_tags=set()
    p.g_forms={'Na1Cl1'}
    p.g_parents={'agm001','agm002'}
    tag='AB_9_spg3'
    stem='AB_oP8_3_a_b'
    p.allow={'agm001':('Na1Cl1',8,stem,tag)}
    def check(pid,form,n,st=stem,t=tag):
        return p.reason(pid+'_'+tag+'_rattled-300-subsampled_X',pid,form,n,st,t,'traj')
    require(check('agm001','Na1Cl1',8)=='repeat' and check('agm003','O1Zn1',2)=='novel','partition identity')
    for result in (check('agm001','Na1Cl1',4),check('agm001','O1Zn1',8),check('agm001','Na1Cl1',8,'AB_cF4_2'),
                   check('agm002','O1Zn1',8),check('agm003','Na1Cl1',2),check('agm001','Na1Cl1',8,t='AB_9_spg4')):
        require(result.startswith('deny/'),'unapproved interpolation')
    p.hard['unknown_shapes'].add((1,1))
    require(check('agm003','O1Zn1',2)=='deny/new_shape_overlap','new exposure')
    p.hard['g_shapes'].add((1,1))
    require(check('agm003','O1Zn1',2)=='novel','represented shape alone is not leakage')
    p.hard['stems'].add(stem)
    require(check('agm001','Na1Cl1',8)=='deny/formula_or_lock','lock supersedes prior training')
    print('Bad/missing/repeated keys, source isolation, interpolation, shape and lock guards passed')


if __name__=='__main__':
    main()
