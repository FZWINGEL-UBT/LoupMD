#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Small CPU edges. Use the same private workstation stack as scale_release."""
import json
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

import scale_base as base
import scale_draw as draw
import scale_materialize as material
import scale_scan as scan


def rounds():
    p = [(10,0),(10,1),(10,2),(11,1),(11,1),(13,1)]
    rows = np.empty(len(p),dtype=scan.DTYPE)
    rows[:] = [(pid,1,i,t,2,*([bytes([i])*32]*4)) for i,(pid,t) in enumerate(p)]
    rows[4]['mic'] = rows[3]['mic']
    prior = {(10,0):1,(10,1):1}
    a,summary = draw.draw(rows,prior,5)
    assert set(a[:3]['pid']) == {10,11,13}
    assert a[a['pid'] == 10][0]['temp'] == 2
    assert set(a['key']) == {0,1,2,3,5} and summary['unique'] == 5
    assert np.array_equal(a[:4],draw.draw(rows[::-1],prior,4)[0])
    try:
        draw.draw(rows,prior,6)
    except ValueError as exc:
        assert 'insufficient unique' in str(exc)
    else:
        raise AssertionError('duplicate geometry accepted')


def labels():
    # Use an isolated workspace so these tests cannot overwrite a live .so.
    parent = 'agm000000123_A_1_spg1_0'
    family, source = 'A_aP2_1_a:H','rattled-300-subsampled'
    uid = parent+'_'+source+'_frame'
    cell = np.array([[4.,0.,0.],[.25,4.,0.],[.2,.1,4.]])
    data = dict(sid=uid,calc_id=source,task_type='Static',parent_id=parent,parent_prototype_label=family)
    r = dict(numbers=[1,1],pbc=[True]*3,cell=cell.tolist(),energy=-3.,data=data,
             positions=[[4.1,.2,.3],[1.1,.2,.3]],forces=[[40.,0.,0.],[-40.,0.,0.]],
             stress=[.01,.02,.03,-.04,.05,-.06])
    z = bytes(r['numbers'])
    scan.old_mic,scan.vocab = set(),{1}

    def read():
        return scan.quality(json.dumps(r).encode(),uid,source,z,family)

    keys,_,_,wrapped,peak,*_ = read()
    text = scan.prep.serialize(False,r,z,cell,wrapped,uid,peak)
    assert b'weight=0.818487553' in text
    material.fidelity(text,uid,z,r,cell)
    try:
        material.fidelity(text.replace(b'-0.06',b'0.06'),uid,z,r,cell)
    except ValueError as exc:
        assert 'E/F/S' in str(exc)
    else:
        raise AssertionError('flipped off-diagonal stress accepted')
    r['positions'].reverse()
    scan.old_mic.add(keys[0])
    assert read() == 'old_mic'
    scan.old_mic.clear()
    r['forces'][1][0] = -39.997
    assert read() == 'drift'
    r['forces'][1][0] = -40.
    r['positions'][0][0] = .8
    assert read() == 'short_contact'


def isolated(d):
    scan.WORK = Path(d)
    scan.init()
    labels()


if __name__ == '__main__':
    rounds()
    # NFS may retain a hidden link while geometry.so is mapped.
    with TemporaryDirectory(dir=base.WORK) as d:
        child = get_context('fork').Process(target=isolated,args=(d,))
        child.start()
        child.join()
        assert child.exitcode == 0
    print('Parent rounds, aliases, wrapping, stress, drift and periodic-contact edges passed')
