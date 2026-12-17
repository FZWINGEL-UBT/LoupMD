#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only, analytic edge cases for integrity.py. No cache inputs."""
import os

import numpy as np

from integrity import DRIFT, FIELDS, MIN, Native, energy_outliers, in_workspace, load_csv, require


def row(cell, pos, force, stress, energy, species, voigt=False):
    def numbers(v):
        return ' '.join(map(str,np.ravel(v)))
    if voigt:
        stress = np.ravel(stress)[[0,4,8,5,2,1]]
    header = (f'{len(pos)}\nLattice="{numbers(cell)}" Properties=species:S:1:pos:R:3:forces:R:3 '
              f'energy={energy} stress="{numbers(stress)}" pbc="T T T"\n')
    return (header+''.join(f'{z} {numbers(x)} {numbers(f)}\n' for z,x,f in zip(species,pos,force,strict=True))).encode()


def check(work):
    native = Native(work)
    require(native.lib.initialize(len(FIELDS),10)==0,'metric schema')
    cell = np.array([[4.,0,0],[3.25,2.1,0],[.5,.3,6.]])
    pos = np.array([[0.,0.,0.],[.82,.14,.12],[1.8,1.8,2.]])
    force = np.array([[5.,.3,-1],[-3.,0.,0.],[-2.,-.3,1.]])
    stress = np.array([[.3,.04,.05],[.04,.2,-.01],[.05,-.01,.31]])
    # Change lattice basis, O(3) frame, origin, images and atom order together.
    R = np.array([[0,1.,0],[1.,0,0],[0,0,1.]])
    U = np.array([[1,1,0],[0,1,0],[0,0,1]])
    move = ((pos+cell[[2,1,0]]+[.5,.7,-.3])@R)[::-1]
    copies = [row(cell,pos,force,stress,-3,'CON'),
              row(U@cell@R,move,(force@R)[::-1],R.T@stress@R,-3,'NOC'),
              row(cell,pos,force,stress,-2,'CON')]
    # A shift against a constant force has zero trapezoid residual.
    disp = np.zeros_like(pos)
    disp[0,0] = .02
    copies.append(row(cell,pos+disp,force,stress,-3-(force*disp).sum(),'CON'))
    values = native.scan('omat24',copies,['C1N1O1']*4)
    require(np.max(values[:,DRIFT])==0 and abs(values[0,MIN]-np.linalg.norm(pos[1]))<1e-12,'forces or MIC')
    native.scan('matpes',[row(cell,pos,force,stress,5,'CON',True)],['C1N1O1'])
    # Same volume and MICs but different lattice: signature-only, not a match.
    z = np.zeros((2,3))
    x = [[0,0,0],[1,0,0]]
    native.scan('omat24',[row(np.diag(c),x,z,stress,-1,'CO') for c in ([4,5,6],[4,4,7.5])],['C1O1']*2)
    # Skew MIC is shorter than fractional rounding (0.49,0.49,0).
    q = np.array([.49,.49,0])@cell
    drift = np.ones_like(z)
    a = native.scan('omat24',[row(cell,[[0,0,0],q],drift,stress,0,'NN')],['N1'])
    require(abs(a[0,MIN]-min(np.linalg.norm(q-c) for c in cell[:2]))<1e-12 and
            abs(a[0,DRIFT]-np.sqrt(3))<1e-12,'skew MIC or net translation')
    output = work/'links.csv'
    require(native.lib.compare(os.fsencode(output))>0,'geometry candidate generation')
    pairs = {frozenset((int(r['i']),int(r['j']))):r for r in load_csv(output)}
    same = pairs[frozenset((0,1))]
    require(int(same['exact_mappings']) and float(same['dF'])<1e-12 and float(same['dS'])<1e-12,
            'equivariant force or stress join')
    require(pairs[frozenset((0,2))]['conflict']=='1' and pairs[frozenset((0,4))]['conflict']=='0',
            'same- vs cross-head label contrast')
    near = pairs[frozenset((0,3))]
    require(near['exact_mappings']=='0' and abs(float(near['dE'])-float(near['force_work']))<1e-11,
            'force-work closure')
    collision = pairs[frozenset((5,6))]
    require(collision['signature']=='1' and collision['mappings']=='0','noncongruent lattice accepted')
    parents = np.array([0,0,1,0,2,3,4,5],np.int32)
    path = work/'support.csv'
    require(native.lib.chemistry(os.fsencode(path),len(parents),parents.ctypes.data)==0,'support')
    contact, = [r for r in load_csv(path) if r['head']=='omat24' and r['kind']=='high' and r['key']=='608']
    require(contact['parents']=='2' and contact['frames']=='4','contact parent overcount')
    eligible,flags = energy_outliers(np.array([1.,-2.,1.,1.,1.,-2.,2.,-3.]),np.array([0,1,0,0,0,1,0,1]))
    require(eligible.sum()==5 and np.flatnonzero(flags).tolist()==[6],'low-support energy attribution')


if __name__=='__main__':
    in_workspace(check)
    print('integrity: analytic geometry, labels and support passed')
