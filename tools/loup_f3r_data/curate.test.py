#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU checks for coordination, parent multiplicity, payload bytes and sham."""
import numpy as np

from curate import AUDIT, Census, SHAPE, balance, in_workspace, require, weighted


def test(work):
    native = Census(work)
    # Parallel carbon chains; an atom sees its own ±a images plus one distinct
    # oxygen neighbor. Beyond the shell the nearest site must still be found.
    raw = (b'2\nLattice="1.7 0 0 0 10 0 0 0 10" pbc="T T T" Properties=species:S:1:pos:R:3:forces:R:3 '
           b'energy=1 stress="0 0 0 0 0 0" weight=1\nC 0 0 0 .099 0 0\nO 0 1.4 0 .1 0 0\n')
    far = raw.replace(b'1.4',b'3.5').replace(b' weight=1',b'')
    offsets = np.arange(0,9,2,dtype=np.int32)
    keys = np.empty(8,np.int32)
    native.scan(0,[raw,far,raw,raw],[b'C1O1']*4,offsets,np.ones(4),keys)
    actual = list(zip(*np.unravel_index(keys[:4],SHAPE)))
    require(actual==[(0,0,6,1,8,0),(0,1,8,0,6,0),(0,0,6,0,8,0),(0,1,8,0,6,0)],actual)
    count = native.count(offsets,keys,np.array([3,5,3,7],np.int32))
    require(count[keys[:4]].tolist()==[2,3,1,3],'parent support')
    for frame in (raw,far):
        require(weighted(frame,.625).replace(b' weight=0.625',b'')==frame.replace(b' weight=1',b''),'payload')
    group = np.array([0,2,0,2,0,2,0,1])
    local,sham,_,_ = balance(np.array([1.,.02,.1,.1,.1,.1,.1,9.]),group)
    for g in range(3):
        a,b = local[group==g],sham[group==g]
        require(np.array_equal(np.sort(a),np.sort(b)) and a.sum()==len(a),'mass')
    require(local.min()==.5 and local.max()==2 and local[-1]==1 and not np.array_equal(local,sham),'limits')
    print('Periodic CN, distinct MIC, force cuts, parent votes, header bytes and bounded sham passed')


if __name__=='__main__':
    in_workspace(test,base=AUDIT)
