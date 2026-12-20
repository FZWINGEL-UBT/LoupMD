#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""FACTO-S reconstruction (arXiv:2611.03276v2): C-only mixed T24, not official weights."""
import os
import sys
from pathlib import Path

import medium_t24 as med
from medium_t24 import SEEDS, g, h, mt, r, require, save, sha256, sp

ARCHIVE = 'f23d43cecdf925ce041f59885db20e4ad2eb3ce46e91100cd9612a3fb2e64243'
MEDIUM = '58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f'
GRAPH = ('s1_edges','s2_edges','radial_fp32')  # no MIRAP 5 Å angular mask or S12
COUNT = 4251136+2*(1920+2*83)


def controls(root):
    previous = root.parent/'loup-f3r-medium-e24'
    signed = g.checked(previous/'results/medium_e24.json',MEDIUM)
    p = g.checked(previous/'prepared.json',signed['prepared'])
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',p['release'])
    build = g.checked(previous/'build.json',p['build'])
    archive = previous/'tools/loup_f3r_screen'
    require(sha256(archive/'medium_t24.py')==p['runner']==ARCHIVE and
            all(sha256(archive/k)==sha256(Path(__file__).parent/k)==v for k,v in p['readers'].items()) and
            sha256(previous/'results/medium_e24.csv')==signed['table_sha256'] and
            sha256(previous/'smoke.json')==signed['smoke'] and sha256(previous/'sample.json')==p['sample'] and
            sha256(root/'census.json')==signed['graph']==mt.GRAPH and
            (root/'rotate_draw.csv').samefile(previous/'rotate_draw.csv') and
            h.portable(r.stamps(root,manifest))==p['inputs'], 'Changed historical artifacts or M5 inputs')
    small,_,_,_,_,commands = med.controls(previous)
    require(build==med.package(previous) and commands==p['commands'] and small['proof']==signed['proof'],
            'Historical command or V47 release drift')
    out = root/'replayed_medium'
    med.report(previous,p,build,manifest,signed['smoke'],out)
    require(sha256(out/'medium_e24.json')==MEDIUM and sha256(out/'medium_e24.csv')==signed['table_sha256'],
            'Shared admission or table does not reproduce M byte for byte')
    plans,invocations = {},{}
    for seed in SEEDS:
        item = signed['fits'][f'MED-{seed}']
        cfg,cmd = item['plan'],item['command']
        require(cfg['initial_G']==sha256(r.anchor(root,seed)) and cmd[-2:]==['--mirap-m','1'] and
                cfg['seed']==seed and cfg['mode']=='T' and cfg['epochs']==24,'Wrong M identity')
        tag = f'FT-{seed}'
        invocations[tag] = [str(root/Path(cmd[0]).relative_to(previous)),*cmd[1:-2],'--facto-s','1']
        plans[tag] = {k:cfg[k] for k in ('host','sm','seed','mode','gpu','initial_G')}
    controls = dict(medium=MEDIUM,table=signed['table_sha256'],smoke=signed['smoke'],sample=p['sample'],
                    shared=sha256(Path(med.__file__)),readers=p['readers'],inputs=p['inputs'],
                    configs=plans,commands=invocations,**{k:p[k] for k in ('epochs','rotation','preflight','ct_runner',
                    'graph','prior','previous','ct','control','release','boundary','proof','draw','uptake','hist','curation')})
    save(root/'controls.json',controls)
    print('CONTROLS',sha256(root/'controls.json'),controls['shared'])


if __name__=='__main__':
    root = Path.cwd()
    require(__debug__ and root.name=='loup-f3r-facto-e24' and os.environ['HOME']==str(root),'Private workspace')
    require(sys.argv[1:]==['controls'] and os.environ['CUDA_VISIBLE_DEVICES']=='','CPU controls only')
    controls(root)
