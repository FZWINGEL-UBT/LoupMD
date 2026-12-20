#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""FACTO-S reconstruction (arXiv:2611.03276v2): C-only mixed T24, not official weights."""
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np

import ceiling

import medium_t24 as med
from medium_t24 import SEEDS, g, h, mt, r, require, save, sha256, sp

ARCHIVE = 'f23d43cecdf925ce041f59885db20e4ad2eb3ce46e91100cd9612a3fb2e64243'
MEDIUM = '58cfd7db8c53d0231af57fe65594dc88131723eb257fe150f1184640a02bc32f'
GRAPH = ('s1_edges','s2_edges','radial_fp32')  # no MIRAP 5 Å angular mask or S12
COUNT = 4251136+2*(1920+2*83)
CONTROL = '621ac19065106c0d55ab8fc4643f0629cbfa0c43e756f21e04b0007df02569f8'
READER = 'eaf12ff1dd034604cb1b381a2f3441b4dada8a4c03068199b7b7f0c3f73c8efe'
GROUPS = {'geometry':(0,20352),'elements':(20352,32640),
          'block0':(32640,667504),'block1':(667504,1586512),'block2':(1586512,2505520),
          'block3':(2505520,3424528),'block4a':(3424528,4114688),
          # Isolated-atom subtraction cancels the last 384 scalar biases.
          'block4b':(4115072,4251136)}
for label,start,width in [('w',4251136,1920),('lambda',4254976,83),('delta',4255142,83)]:
    for i,head in enumerate(med.HEADS):
        GROUPS[f'{head}_{label}'] = (start+i*width,start+(i+1)*width)


def capacity(root):
    # Bound the unified primal+tangent arena at both independent high-water marks.
    cap = g.checked(root/'census.json',mt.GRAPH)['capacity']
    shape = cap['device_capacity']
    n = shape['atoms']+83
    e = 2*((shape['s1_edges']+1)//2)
    arena = 4*(2*45600*n+1334*e+5*e//2+3*n+2)
    limit = dict(device_capacity=shape,arena_bytes=arena,device_allowance_bytes=3*sp.GIB,
                 host_bytes=cap['host_bytes'],min_available_gib=max(145,cap['min_available_gib']))
    require(shape['s2_edges']==0 and arena+limit['device_allowance_bytes']<14336*2**20 and
            limit['host_bytes']<limit['min_available_gib']*sp.GIB,'Not enough memory headroom')
    return limit


def model(path,anchor,initial):
    header = g.header(anchor)
    cfg,weights = ceiling.checkpoint(path,48,header['species'],heads=med.HEADS)
    require(cfg['width']==COUNT and cfg['stats'] is None and cfg['e0']==header['e0_sha256'],
            'Changed split, E0 or unexpected normalization')
    header['config_sha256'] = cfg['config']
    w = weights[:,4251136:4254976].reshape(2,2,1920)
    if initial:
        require(np.array_equal(*weights) and np.array_equal(*w[0]) and np.any(w[0,0]) and
                np.all(weights[0,4254976:4255142]==1) and not weights[0,4255142:].any(),
                'Wrong V48 scratch live/EMA, w, lambda or delta')
    else:
        require(all(not np.array_equal(*pair) for pair in w),'Unsplit source readouts')
    hashes = {k:[hashlib.sha256(v[a:b]).hexdigest() for v in weights] for k,(a,b) in GROUPS.items()}
    hashes['params'] = [hashlib.sha256(v).hexdigest() for v in weights]
    return header,hashes


def engagement(folder,anchor,start):
    header,init = model(folder/'epoch-0.loupf',anchor,True)
    last,terminal = model(folder/'final.loupf',anchor,False)
    require(header==last and header['config_sha256']==start['cfg'] and init['params']==[start['param']]*2
            and sha256(folder/'epoch-0.loupf')==start['sha'],'Wrong V48 init or metadata')
    for key in GROUPS:
        require(all(a!=b for a,b in zip(init[key],terminal[key],strict=True)),f'Idle V48 group: {key}')
    return dict(header=header,init=init,terminal=terminal)


def banner(text,anchor,total,epochs,terminal):
    require(all(v in text for v in (f'Loaded checkpoint {anchor} ','[S1] FACTO-S=1 reconstruction',
            '[S1] ACE backbone=0','[SOAP] centered projected variance',f'[Checkpoint] Saved {terminal} [OK]',
            'S=83 heads=2 s1_kind=7',' zbl=4 ',' H1=384 H_exp=0 rc=(6.00,6.00,0.00)',med.BANNER,
            f'params={COUNT} | train={total} valid=1024 test=0',
            f'[Budget] pair_context=0 message_pass=0 epoch_samples={epochs[0]} updates={epochs[1]}')) and
            not any(v in text for v in ('[MIRAP]','[S1] MIRAP-M=1','[S1] MIRAP-S=1','standardization_s=')),
            'Wrong FACTO-S reconstruction, core, C objective or schedule')


def metrics(folder,arm):
    root = folder.parents[1]
    spec = sp.load(folder/'plan.json')
    seed = spec['seed']
    info = g.checked(root/'build.json',spec['build'])
    anchor = r.anchor(root,seed)
    require(arm==spec['arm']=='FT' and folder.name==f'FT-{seed}' and spec['mode']=='T' and spec['epochs']==24
            and spec['md']==info['pin'] and sha256(anchor)==spec['initial_G'],'Wrong FT anchor, budget or release')
    result = engagement(folder,anchor,info['starts'][str(seed)])
    text = (folder/'train.log').read_text()
    banner(text,anchor,5000000,(1048576,98304),'final.loupf')
    curve,valid = med.trajectory(folder,text,seed,277,GRAPH)
    return dict(result,initial_valid=valid,curve=curve)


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


def reference(root):
    p = g.checked(root/'controls.json',CONTROL)
    require(sha256(Path(med.__file__))==p['shared'] and sha256(Path(ceiling.__file__))==READER and
            all(sha256(Path(__file__).parent/k)==v for k,v in p['readers'].items()) and
            sha256(root/'census.json')==p['graph']==mt.GRAPH and sha256(root/'rotate_draw.csv')==p['draw'] and
            sha256(root/'replayed_medium/medium_e24.json')==p['medium']==MEDIUM and
            sha256(root/'replayed_medium/medium_e24.csv')==p['table'],'Different controls or readers')
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',p['release'])
    require(h.portable(r.stamps(root,manifest))==p['inputs'],'Changed M5 input identity')
    return p,manifest


def package(root,pin,sums,qa):
    pkg = root.parent/'loup-f3r-kernel/facto48'
    info = ceiling.package(pin,sums,qa,pkg=pkg)
    hashes = {k:v for v,k in (l.split() for l in (pkg/'sha256sums').read_text().splitlines())}
    require(hashes['qa/receipt.json']==qa and (root/'source.tar').samefile(pkg/'source.tar'),'Wrong QA or archive')
    builds = {}
    for sm,binaries in info['binaries'].items():
        src = root/('src'+sm)
        path = Path(src.name)/f'build/loup_f_md/sm_{sm}/loup_f_md'
        require(src.samefile(pkg/src.name) and sha256(pkg/path)==hashes[str(path)],'Changed native MD build')
        builds[sm] = dict(md=hashes[str(path)],binaries=binaries)
    q = g.checked(pkg/'qa/init.json',hashes['qa/init.json'])
    starts = {}
    for seed,tag in zip(SEEDS,('C','seed43','seed44'),strict=True):
        initial = pkg/'qa'/tag/'epoch-0.loupf'
        item = q[tag]
        header,init = model(initial,r.anchor(root,seed),True)
        require(item['heads']==list(med.HEADS) and item['seed']==seed and item['cfg']==header['config_sha256']
                and item['sha']==sha256(initial)==hashes[f'qa/{tag}/epoch-0.loupf']
                and init['params']==[item['param']]*2,'Incorrect independent scratch identity')
        starts[str(seed)] = {k:item[k] for k in ('param','cfg','sha')}
    require(len({v['param'] for v in starts.values()})==3,'Repeated scratch weights')
    return dict(package=str(pkg),pin=pin,archive=info['source'],sha256sums=sums,qa=qa,builds=builds,starts=starts)


def smoke(root,p,build):
    """Use the native release's one 40-update smoke, never a new pilot fit."""
    pkg = Path(build['package'])
    sums = {k:v for v,k in (l.split() for l in (pkg/'sha256sums').read_text().splitlines())}
    prior = root.parent/'loup-f3r-medium-e24'
    sample = g.checked(prior/'sample.json',p['sample'])
    c = g.checked(prior/'smoke.json',p['smoke'])
    require(all(sha256(prior/'smoke'/k)==v['sha256'] for k,v in sample['files'].items()),'Changed T42 subset')
    proof = g.checked(pkg/'qa/receipt.json',build['qa'])['training']['C40']
    cmd = g.checked(pkg/'qa/C40.args.json',sums['qa/C40.args.json'])
    tokens = c['command'][1:-2]
    for key in ('--save-epochs','--save-ckpt'):
        i = tokens.index(key)+1
        tokens[i] = 'C40/'+tokens[i]
    require(cmd[1:]==[*tokens,'--facto-s','1'] and
            proof['binary_sha']==sha256(Path(cmd[0]))==build['builds']['86']['binaries']['loup_f_train'],
            'Wrong final-release trainer, smoke inputs, objective, model or steps')
    folder = pkg/'qa/C40'
    anchor = r.anchor(root,42)
    text = ceiling.pinned(pkg/'qa/C40.log',sums['qa/C40.log']).read_text()
    banner(text,anchor,med.PREFIX,(med.PREFIX,40),cmd[cmd.index('--save-ckpt')+1])
    engagement(folder,anchor,build['starts']['42'])
    original = ceiling.pinned(prior/'smoke/MED-42/train.log',c['log_sha256']).read_text()
    draw, = med.fields(text,'Draw')
    require([draw]==med.fields(original,'Draw'),'Different calibration permutation')
    work, = med.fields(text,'Work')
    audit, = med.fields(text,'SOAP-Audit')
    require(all(work[k]==c['work'][k] for k in g.train.WORK) and 0<float(work['train_s'])<math.inf and
            audit['total_blocks']=='277' and audit['guarded']==audit['excess_blocks']=='0' and
            proof['epoch0']==sums['qa/C40/epoch-0.loupf']==build['starts']['42']['sha'] and
            proof['trained']==sha256(folder/'final.loupf')==sums['qa/C40/final.loupf'],
            'Unverified final V48 activation or timing')
    return dict(sample=p['sample'],work=work,draw=draw['hash'],log=sums['qa/C40.log'],
                command=sums['qa/C40.args.json'],trainer=proof['binary_sha'],final=proof['trained'])


def prepare(root,pin,sums,qa):
    p,manifest = reference(root)
    info = package(root,pin,sums,qa)
    calibration = smoke(root,p,info)
    sp.verify_data(root,manifest)
    require(h.portable(r.stamps(root,manifest))==p['inputs'],'Input changed during preflight')
    frozen = g.checked(root.parent/'loup-f3r-medium-e24/frozen.json',
                       sp.load(root/'replayed_medium/medium_e24.json')['fits']['MED-42']['plan']['frozen'])
    frozen.update(backbone='F',orders={host:['FT'] for host in mt.STATIONS})
    save(root/'frozen.json',frozen)
    save(root/'build.json',info)
    p.update(backbone='F',calibration=calibration,capacity=capacity(root),controls=CONTROL,reader=READER,
             runner=sha256(Path(__file__)),build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json'))
    save(root/'prepared.json',p)
    print('PREPARED',sha256(root/'prepared.json'),p['build'],p['capacity'],calibration)


def approved(root,seal):
    p = g.checked(root/'prepared.json',seal)
    old,manifest = reference(root)
    info = g.checked(root/'build.json',p['build'])
    require(p['runner']==sha256(Path(__file__)) and p['controls']==CONTROL and p['reader']==READER and
            p['frozen']==sha256(root/'frozen.json') and all(p[k]==v for k,v in old.items()) and
            p['capacity']==capacity(root) and info==package(root,info['pin'],info['sha256sums'],info['qa']) and
            p['calibration']==smoke(root,p,info),'Changed FT release')
    return p,info,manifest


def plan(root,p,build,name):
    cfg = p['configs'][name]
    return dict(cfg,md=build['pin'],source=build['archive'],architecture='F',arm='FT',
                binaries=build['builds'][str(cfg['sm'])]['binaries'],prepared=sha256(root/'prepared.json'),
                **{k:p[k] for k in ('epochs','runner','preflight','frozen','curation','release','boundary','proof',
                                     'build','graph','rotation','ct_runner','prior','previous','ct','medium')})


def report(root,p,build,manifest):
    sp.verify_data(root,manifest)
    fits,rows = med.collect(root,p,build,plan,metrics)
    table = med.publish(root/'results','facto_e24',rows)
    save(table.with_suffix('.json'),dict(scope='FACTO-S reconstruction, terminal C only. Internal VALID only.',
         root=str(root),build=build,prepared=sha256(root/'prepared.json'),fits=fits,table_sha256=sha256(table),
         **{k:p[k] for k in ('epochs','backbone','calibration','controls','prior','previous','medium','ct','graph',
                             'control','release','boundary','proof','draw','uptake','hist','curation')}))
    print('SIGNED',sha256(table.with_suffix('.json')),sha256(table))


def main(root,action,*args):
    require(__debug__ and root.name=='loup-f3r-facto-e24' and os.environ['HOME']==str(root),'Private workspace')
    if action!='fit':
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    if action=='controls':
        return controls(root)
    if action=='prepare':
        return prepare(root,*args)
    p,build,manifest = approved(root,args[0])
    if action=='report':
        return report(root,p,build,manifest)
    require(action=='fit' and str(ceiling.GUARD).encode() in Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0')
            and sha256(ceiling.GUARD)==ceiling.GUARD_SHA,'Direct owner guard required')
    name = f'FT-{int(args[1])}'
    med.execute(root,p,manifest,plan(root,p,build,name),p['commands'][name],metrics)


if __name__=='__main__':
    main(Path.cwd(),*sys.argv[1:])
