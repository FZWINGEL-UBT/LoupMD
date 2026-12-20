#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-M, Table S2 (arXiv:2612.16718), C only on the complete mixed T24 rotation."""
import csv
import hashlib
import math
import os
import platform
import re
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

import mt72 as h
import s29_bridge as bridge
from mt72 import HEADS, SEEDS, digests, fields, g, mt, mt_leto, pre, r, require, save, sha256, sp

PIN = '3d548451a94f33ac45ee67874d8cc16ebf0770e9'
SUMS = '0be75c9189623fbeb4855bfcef29d03f37fbb1b5fc293bbff628229cf5fc09f4'
QA = 'd3115f449efacbd28b88ba049ee6e13153c3d5331088d3ecfbb4fd220f0ac973'
COUNT = 1530094
BANNER = ('[Recipe] shape=squared stress_unit=stress force_reduction=frame force_sites=12 '
          'wE=1 wF=20 wS=100 clip=1 soap_refresh=32 soap_lr_mult=1.5')
PREFIX = 40*256


def sample(root):
    require(sha256(Path(bridge.__file__))=='2e18b104f55806aeb7291a3a8a2e42c843e0ae74766613d6dfbe08f021ab6a35',
            'Different source byte reader')
    proof = root.parent/'loup-f3r-rotate-proof'
    manifest = g.checked(proof/'proof.json',bridge.PROOF)
    path = proof/'T-42.bin'
    require(sha256(path)==manifest['orders'][path.name], 'Wrong T42 draw')
    with path.open('rb') as src:
        prefix = src.read(4*PREFIX)
    indices = struct.unpack(f'<{PREFIX}I',prefix)
    rows = bridge.batch_rows(root,{42:indices})
    batch = dict(order=manifest['orders'][path.name],prefix=hashlib.sha256(prefix).hexdigest(),
                 atoms=sum(int(rows[i].split(b'\n',1)[0]) for i in indices),frames=PREFIX,files={})
    for head in HEADS:
        file = root/'smoke'/f'{head}.xyz'
        with file.open('xb') as f:
            count = 0
            for i in indices:
                if (i<bridge.MAT)==(head=='matpes'):
                    f.write(rows[i])
                    count += 1
        require(count>0, 'Missing head')
        batch['files'][file.name] = dict(rows=count,sha256=sha256(file))
    save(root/'sample.json',batch)
    print('SAMPLE',sha256(root/'sample.json'),batch)


def model(path,anchor,initial,offsets):
    header = g.header(anchor)
    with anchor.open('rb') as src, path.open('rb') as f:
        require(f.read(16)==struct.pack('<8sII',b'LOUPFV47',47,2632), 'Not V47')
        cfg = f.read(2632)
        src.seek(16)
        require(cfg[:340]==src.read(340) and struct.unpack_from('<i',cfg,2616)==(0,) and
                struct.unpack_from('<i',cfg,2624)==(1,), 'Wrong vocab or M preset')
        src.seek(16+2592)
        n = anchor.stat().st_size-src.tell()-4-16*r.N
        require(f.read(n)==src.read(n), 'Changed head metadata or E0')
        stats = np.frombuffer(f.read(786*8),dtype='<f8')
        require(stats.size==786 and np.isfinite(stats).all() and (stats[393:]>0).all() and
                f.read(4)==struct.pack('<i',COUNT) and path.stat().st_size==f.tell()+16*COUNT,'Bad S12 or count')
        params = np.memmap(path,mode='r',dtype='<f8',offset=f.tell(),shape=(2,COUNT))
    header.update(config_sha256=hashlib.sha256(cfg).hexdigest(),s12_sha256=hashlib.sha256(stats).hexdigest())
    require(np.isfinite(params).all(), 'Nonfinite V47 weights')
    readouts = params[:,-2*83*649:]
    if initial:
        require(not readouts.any() and np.array_equal(*params), 'Nonzero readout or unpaired EMA')
    else:
        require(readouts[:,-2*83*393:].reshape(2,2,83,393).any(axis=(2,3)).all(), 'Idle linear head')
    ends = offsets[1:]+[COUNT]
    hashes = {str(a):[hashlib.sha256(row[a:b]).hexdigest() for row in params]
              for a,b in zip(offsets,ends,strict=True)}
    hashes['params'] = [hashlib.sha256(row).hexdigest() for row in params]
    return header,hashes


def package(root):
    pkg = root.parent/'loup-f3r-kernel/mirap47'
    require(sha256(pkg/'sha256sums')==SUMS, 'Unapproved V47 package')
    hashes = {k:v for v,k in (l.split() for l in (pkg/'sha256sums').read_text().splitlines())}
    archive = root/'source.tar'
    with tarfile.open(archive,'r:') as src:
        require(src.pax_headers.get('comment')==PIN and archive.samefile(pkg/'source.tar') and
                sha256(archive)==hashes['source.tar'], 'Unapproved source')
    qa = g.checked(pkg/'qa/receipt.json',QA)
    require(qa['cross_arch']['identical_epoch_zero'], 'V47 initial mismatch between capabilities')
    proofs = g.checked(pkg/'qa/init.json',hashes['qa/init.json'])
    offsets = sorted(int(k) for k in proofs['C']['deltas'])
    require(len(offsets)==30 and offsets[0]==0 and offsets[-2:]==[1422360,1464856], 'Wrong group layout')
    starts,builds = {},{}
    for seed,tag in zip(SEEDS,('C','seed43','seed44'),strict=True):
        q = proofs[tag]
        ini = pkg/'qa'/tag/'epoch-0.loupf'
        header,first = model(ini,r.anchor(root,seed),True,offsets)
        require(q['seed']==seed and q['heads']==list(HEADS) and sha256(ini)==q['sha'] and
                first['params']==[q['param']]*2 and q['cfg']==header['config_sha256'], 'Wrong scratch V47 QA')
        starts[str(seed)] = dict(param=q['param'],config=q['cfg'],qa=q['sha'])
    require(len({x['param'] for x in starts.values()})==3, 'Duplicated seed')
    for sm in (86,89):
        src = root/f'src{sm}'
        require(src.samefile(pkg/src.name), 'Wrong binary root')
        paths = [pre.GATE/'bin'/k for k in g.angular.TARGETS]+[Path(f'build/loup_f_md/sm_{sm}/loup_f_md')]
        files = {path.name:sha256(src/path) for path in paths}
        require(all(files[path.name]==hashes[(Path(src.name)/path).as_posix()] for path in paths), 'Changed V47 binary')
        builds[str(sm)] = dict(md=files.pop('loup_f_md'),binaries=files)
    return dict(pin=PIN,package=str(pkg),archive=hashes['source.tar'],sha256sums=SUMS,qa=QA,
                starts=starts,builds=builds,offsets=offsets)


def controls(root):
    short = root.parent/'loup-f3r-mt-e24'
    previous = g.checked(short/'results/mt_e24.json',h.PREVIOUS)
    before = g.checked(short/'prepared.json',previous['prepared'])
    _,_,_,manifest,refs,graph,_ = mt_leto.admission(short)
    require(previous['prior']==mt.ct.PRIOR and sha256(short/'results/mt_e24.csv')==previous['table_sha256'] and
            (root/'rotate_draw.csv').samefile(short/'rotate_draw.csv') and sha256(root/'census.json')==mt.GRAPH and
            previous['proof']==bridge.PROOF and previous['release']==bridge.M5, 'Changed MT controls')
    base = g.checked(root.parent/'loup-f3r-rotate-e24/results/rotate_e24.json',mt.ct.PRIOR)
    configs,commands = {},{}
    for seed in SEEDS:
        arm = f'MT-{seed}'
        folder = short/'runs'/arm
        item = previous['fits'][arm]
        files = g.checked(folder/'fit.json',item['fit_sha256'])['files']
        require(all(sha256(folder/k)==files[k] for k in ('plan.json','command.json','train.log','epoch-0.loupf',
                'epoch-24.loupf','final.loupf')) and item['final']==files['epoch-24.loupf']==files['final.loupf'] and
                item['command']==sp.load(folder/'command.json')==before['commands'][arm], 'Dirty MT fit')
        ref = mt.read_record(folder,refs[seed]['CT'],graph,previous['build']['starts'][str(seed)])
        ref.pop('curve')
        require(all(item[k]==v for k,v in ref.items()), 'Historical M-S did not reproduce')
        b = base['fits'][f'BT-{seed}']
        cmd = item['command']
        require(cmd[1:-2]==b['command'][1:-2] and cmd[-2:]==['--mirap-s','1'] and
                sha256(r.anchor(root,seed))==item['plan']['initial_G']==b['plan']['initial_G'] and
                cmd[cmd.index('--load-ckpt')+1]==str(r.anchor(root,seed)), 'Incompatible T recipe')
        exe = root/Path(cmd[0]).relative_to(short)
        name = f'MED-{seed}'
        commands[name] = [str(exe),*cmd[1:-2],'--mirap-m','1']
        configs[name] = dict(item['plan'],host=b['plan']['host'],gpu=b['plan']['gpu'])
    return previous,before,manifest,graph,configs,commands


def prepare(root,digest):
    previous,before,manifest,graph,configs,commands = controls(root)
    info = package(root)
    # Native maximum allocated capacities, not the mean atom/edge counts. No edge tape.
    cap = dict(graph['capacity'])
    shape = cap['device_capacity']
    additional = 1111040*shape['frames']+9520*shape['atoms']+864*83+2192+14210016
    cap.update(medium_increment_bytes=additional,optimizer_allowance_bytes=512*2**20)
    cap['device_bytes'] = cap['variable_device_bound_bytes']+additional+cap['optimizer_allowance_bytes']
    require(cap['device_bytes']<14336*2**20 and cap['min_available_gib']>=145, 'Insufficient margin')
    sample = g.checked(root/'sample.json',digest)
    require(sample['frames']==PREFIX and all(sha256(root/'smoke'/k)==v['sha256'] for k,v in sample['files'].items()),
            'Wrong smoke subset')
    stamp = r.stamps(root,manifest)
    sp.verify_data(root,manifest)
    require(stamp==r.stamps(root,manifest), 'Inputs changed while admitting')
    save(root/'build.json',info)
    frozen = g.checked(root.parent/'loup-f3r-mt-e24/frozen.json',before['frozen'])
    frozen.update(backbone='MED',orders={host:['MED'] for host in mt.STATIONS})
    save(root/'frozen.json',frozen)
    p = dict(before,backbone='MED',commands=commands,configs=configs,capacity=cap,previous=h.PREVIOUS,
             runner=sha256(Path(__file__)),build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json'),
             sample=digest,inputs=h.portable(stamp),readers={v.name:sha256(v) for v in Path(__file__).parent.glob('*.py')
                                                       if v.name!=Path(__file__).name})
    save(root/'prepared.json',p)
    print('PREPARED',sha256(root/'prepared.json'),p['build'],cap,flush=True)


def approved(root,seal):
    p = g.checked(root/'prepared.json',seal)
    build = g.checked(root/'build.json',p['build'])
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',p['release'])
    require(sha256(Path(__file__))==p['runner'] and sha256(root/'census.json')==p['graph']==mt.GRAPH and
            sha256(root/'frozen.json')==p['frozen'] and
            all(sha256(Path(__file__).parent/k)==v for k,v in p['readers'].items()) and
            h.portable(r.stamps(root,manifest))==p['inputs'] and package(root)==build,'Changed V47 admission')
    return p,build,manifest


def plan(root,p,build,name):
    cfg = p['configs'][name]
    return dict(cfg,md=PIN,source=build['archive'],architecture='MED',arm='MED',previous=h.PREVIOUS,
                binaries=build['builds'][str(cfg['sm'])]['binaries'],prepared=sha256(root/'prepared.json'),
                runner=p['runner'],frozen=p['frozen'],build=p['build'])


def metrics(folder,arm):
    root = folder.parents[1]
    spec = sp.load(folder/'plan.json')
    seed = spec['seed']
    info = g.checked(root/'build.json',spec['build'])
    start = info['starts'][str(seed)]
    anchor = r.anchor(root,seed)
    require(arm==spec['arm']=='MED' and folder.name==f'MED-{seed}' and sha256(anchor)==spec['initial_G'] and
            spec['md']==info['pin']==PIN and spec['mode']=='T' and spec['epochs']==24,'Wrong MED identity')
    header,init = model(folder/'epoch-0.loupf',anchor,True,info['offsets'])
    end,terminal = model(folder/'final.loupf',anchor,False,info['offsets'])
    require(header==end and header['config_sha256']==start['config'] and init['params']==[start['param']]*2 and
            all(init[k][i]!=terminal[k][i] for k in init for i in range(2)), 'Wrong M start, S12 drift or inactive group')
    text = (folder/'train.log').read_text()
    pilot = folder.parent.name=='smoke'
    n,updates,epochs = (PREFIX,40,1) if pilot else (1048576,98304,24)
    require(all(v in text for v in (f'Loaded checkpoint {anchor} ', '[S1] MIRAP-M=1', BANNER,
            '[S1] ACE backbone=0','[SOAP] centered projected variance','[Checkpoint] Saved final.loupf [OK]',
            'S=83 heads=2 s1_kind=6','zbl=3 k2=2 H1=256 H_exp=0 rc=(6.00,5.00,0.00)',
            f'params={COUNT} | train={PREFIX if pilot else 5000000} valid=1024 test=0',
            f'[Budget] pair_context=0 message_pass=0 epoch_samples={n} updates={updates}')) and
            '[S1] MIRAP-S=1' not in text,'Wrong width, recipe, budget or terminal')
    norm, = fields(text,'MIRAP')
    seconds = float(norm['normalization_s'])
    require(math.isfinite(seconds) and seconds>0,'Invalid S12')
    if not pilot:
        graph = g.checked(root/'census.json',mt.GRAPH)
        require(norm['hash']==graph['eligible_fnv'] and int(norm['frames'])==graph['eligible_frames']==4681912
                and int(norm['atoms'])==graph['eligible_atoms'],'Wrong S12 support')
    curve,initial_valid = trajectory(folder,text,seed,126,h.GEOMETRY,pilot,norm)
    return dict(header=header,init=init,terminal=terminal,normalization_s=seconds,support_fnv=norm['hash'],
                initial_valid=initial_valid,curve=curve)


def trajectory(folder,text,seed,blocks,geometry,pilot=False,norm=None):
    """C objective and T draw replay. Callers opt into geometry fields, not another model's masks."""
    root = folder.parents[1]
    n,epochs = (PREFIX,1) if pilot else (1048576,24)
    audit = fields(text,'SOAP-Audit')
    require(len(audit)==epochs and all(int(v['total_blocks'])==blocks for v in audit),'Invalid SOAP layout')
    require([(int(v['epoch']),int(v['updates']),v['path']) for v in fields(text,'Snapshot')]==
            [(i,i*n//256,f'epoch-{i}.loupf') for i in range(epochs+1)],'Missing checkpoint')
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    require([int(i) for i,_ in losses]==list(range(1,epochs+1)) and all(0<=float(v)<math.inf for _,v in losses),
            'Missing or nonfinite training loss')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(v[0],v[4]) for v in valid]==[(h,'512') for h in HEADS]*(epochs+1) and
            all(0<=float(x)<math.inf for v in valid for x in v[1:4]),'Missing or nonfinite monitor')
    def heads(i):
        return {v[0]:dict(zip('EFS',map(float,v[1:4]))) for v in valid[2*i:2*i+2]}
    work = fields(text,'Work')
    if pilot:
        sample = g.checked(root/'sample.json',sp.load(root/'prepared.json')['sample'])
        w, = work
        require(int(norm['frames'])==int(w['structures'])==PREFIX and int(norm['atoms'])==int(w['atoms'])==sample['atoms']
                and int(w['updates'])==40 and int(w['s1_edges'])>0 and int(w['s2_edges'])==int(w['tail_edges'])==0 and
                0<float(w['train_s'])<math.inf,'Wrong smoke work')
        curve = [dict(w,loss=float(losses[0][1]),train_s=float(w['train_s']))]
    else:
        graph = g.checked(root/'census.json',mt.GRAPH)
        require(g.BALANCE in text and
                '[Parent] mode=rotate anchor=1474560 parents=1474556 eligible=4137311 excluded=318088 period=24' in text,
                'Wrong parent stream or quotas')
        curve = []
        geo = (v for v in graph['epochs'] if v['seed']==seed)
        for i,row,w,d,q in zip(range(1,25),geo,work,fields(text,'Draw'),fields(text,'ParentDraw'),strict=True):
            target = dict(updates=4096*i,structures=1048576*i,tail_edges=0,**{k:row[k] for k in (*h.WORK,*geometry)})
            clock = float(w['train_s'])
            require(i==row['epoch']==int(d['epoch'])==int(q['epoch']) and d['hash']==row['draw'] and
                    q['parent']==row['parent_fnv'] and all(int(w[k])==target[k] for k in g.train.WORK) and
                    (curve[-1]['train_s'] if curve else 0)<clock<math.inf,f'Wrong T draw, dose, geometry or clock E{i}')
            curve.append(dict(target,loss=float(losses[i-1][1]),train_s=clock,valid=heads(i)))
    return curve,heads(0)


def launch(root,p,build,manifest,pilot,seed):
    name = f'MED-{seed}'
    cfg = plan(root,p,build,name)
    cmd = p['commands'][name]
    if pilot:
        sample = g.checked(root/'sample.json',p['sample'])
        require(seed==42 and all(sha256(root/'smoke'/k)==v['sha256'] for k,v in sample['files'].items()),
                'Changed T prefix')
        train = [v for k in HEADS for v in ('--train-head',f'{k}={root}/smoke/{k}.xyz')]
        cmd = [cmd[0],*train,*cmd[cmd.index('--valid-head'):cmd.index('--epoch-samples')],
               '--epoch-samples',str(PREFIX),'--batch','256','--epochs','1',
               *cmd[cmd.index('--load-ckpt'):cmd.index('--parent-draw')],*cmd[-2:]]
    execute(root,p,manifest,cfg,cmd,metrics,pilot)


def execute(root,p,manifest,cfg,cmd,read_fit,pilot=False):
    """One already-authorized fit, rechecking the hardware immediately before execution."""
    seed = cfg['seed']
    name = f"{cfg['arm']}-{seed}"
    folder = root/('smoke' if pilot else 'pending')/name
    require(platform.node().split('.')[0]==cfg['host'] and sha256(r.anchor(root,seed))==cfg['initial_G'] and
            sha256(Path(cmd[0]))==cfg['binaries']['loup_f_train'],'Unexpected device, anchor or binary')
    require(not (root/'runs'/name).exists(),'Existing terminal')
    stamp = r.stamps(root,manifest)
    memory = r.scale.hardware(cfg,p['capacity'])
    if memory['util_pct'] or memory['gpu_free_mib']!={86:15967,89:20010}[cfg['sm']] or subprocess.check_output(
            ['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise SystemExit(75)
    folder.mkdir()
    save(folder/'plan.json',cfg)
    save(folder/'command.json',cmd)
    print('LAUNCH',folder,flush=True)
    if pilot:
        monitor = subprocess.Popen(['stdbuf','-oL','nvidia-smi','--query-gpu=memory.free',
                                    '--format=csv,noheader,nounits','-lms','20'],stdout=subprocess.PIPE,text=True)
    try:
        begin = time.perf_counter()
        with (folder/'train.log').open('xb') as out,(folder/'train.stderr').open('xb') as err:
            subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                           cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-begin
    finally:
        if pilot:
            monitor.terminate()
            readings = monitor.communicate()[0].splitlines()
    require(stamp==r.stamps(root,manifest),'TRAIN changed during run')
    record = read_fit(folder,cfg['arm'])
    if pilot:
        save(folder/'free_mib.json',readings)
        memory['min_sample_mib'] = min(map(int,readings))
        require(len(readings)>=5 and 4096<memory['min_sample_mib']<memory['gpu_free_mib'],'Smoke memory gate')
    files = digests(folder)
    require(all(f'epoch-{i}.loupf' in files for i in range(2 if pilot else 25)) and
            files[f'epoch-{1 if pilot else 24}.loupf']==files['final.loupf'],'Missing epoch or EMA mismatch')
    memory['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.json',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory,inputs=stamp))
    if not pilot:
        folder.rename(root/'runs'/name)
    print('READY',name,files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def admitted(folder,cfg,read_fit=metrics):
    receipt = sp.load(folder/'fit.json')
    files = receipt['files']
    require(cfg==sp.load(folder/'plan.json') and all(sha256(folder/k)==v for k,v in files.items()) and
            receipt['final']==files['final.loupf'] and receipt['memory']['peak_kib']==int((folder/'peak_kib').read_text())>0
            and receipt['memory']['util_pct']==0,'Changed terminal or resources')
    record = read_fit(folder,cfg['arm'])
    require(receipt['wall_s']>=record.get('normalization_s',0)+record['curve'][-1]['train_s'],'Missing wall time')
    return dict(plan=cfg,command=sp.load(folder/'command.json'),fit_sha256=sha256(folder/'fit.json'),
                wall_s=receipt['wall_s'],log_sha256=files['train.log'],final=receipt['final'],
                initial=files['epoch-0.loupf'],memory=receipt['memory'],**record)


def gate(root,p,build):
    folder = root/'smoke/MED-42'
    require((root/'smoke.exit').read_text().strip()=='0','Smoke guard did not release')
    result = admitted(folder,plan(root,p,build,folder.name))
    work, = result.pop('curve')
    save(root/'smoke.json',dict(scope='40 updates; diagnostic subset only',sample=p['sample'],work=work,
         idle=sha256(root/'smoke.idle'),guard=sha256(root/'smoke.log'),**result))
    print('SMOKE',sha256(root/'smoke.json'),work,result['wall_s'],result['memory'])


def collect(root,p,build,plan_fit,read_fit):
    fits,rows = {},[]
    for name in p['commands']:
        folder = root/'runs'/name
        cfg = plan_fit(root,p,build,name)
        host = cfg['host']
        require((root/f'{host}.exit').read_text().strip()=='0','Guard did not exit cleanly')
        item = admitted(folder,cfg,read_fit)
        files = sp.load(folder/'fit.json')['files']
        require(item['command']==p['commands'][name] and files['epoch-24.loupf']==item['final'] and
                item['memory']['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                item['memory']['gpu_free_mib']>=14336,'Changed command or resource envelope')
        fits[name] = dict(item,idle=sha256(root/f'{host}.idle'),guard=sha256(root/f'{host}.log'))
        for row in fits[name].pop('curve'):
            rows.append(dict(arm=cfg['arm'],architecture=cfg['architecture'],mode='T',seed=cfg['seed'],host=host,
                **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
    return fits,rows


def publish(out,stem,rows):
    out.mkdir()
    table = out/(stem+'.csv')
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return table


def report(root,p,build,manifest,seal,out=None):
    sp.verify_data(root,manifest)
    fits,rows = collect(root,p,build,plan,metrics)
    out = out or root/'results'
    table = publish(out,'medium_e24',rows)
    save(out/'medium_e24.json',dict(scope='MED only vs archived S-C and B-C; internal VALID only.',root=str(root),
        build=build,prepared=sha256(root/'prepared.json'),smoke=seal,table_sha256=sha256(table),fits=fits,
        **{k:p[k] for k in ('epochs','backbone','prior','previous','ct','graph','control','release',
                             'boundary','proof','draw','uptake','hist','curation')}))
    print('SIGNED',sha256(out/'medium_e24.json'),sha256(table))


def main(op,*args):
    root = Path.cwd()
    require(__debug__ and root.name=='loup-f3r-medium-e24' and os.environ['HOME']==str(root),'Private workspace')
    if op=='sample':
        return sample(root)
    if op=='prepare':
        return prepare(root,*args)
    p,build,manifest = approved(root,args[0])
    if op=='smoke':
        return launch(root,p,build,manifest,True,42)
    if op=='gate':
        return gate(root,p,build)
    smoke = g.checked(root/'smoke.json',args[1])
    require(smoke['plan']['prepared']==args[0] and smoke['sample']==p['sample'] and
            smoke['fit_sha256']==sha256(root/'smoke/MED-42/fit.json'),'Wrong smoke authorization')
    if op=='fit':
        return launch(root,p,build,manifest,False,int(args[2]))
    if op=='report':
        return report(root,p,build,manifest,args[1])
    raise ValueError(op)


if __name__=='__main__':
    main(*sys.argv[1:])
