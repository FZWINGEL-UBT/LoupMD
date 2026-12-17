#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Clean V42 G/S/L E24: prepare on CPU, fit one guarded triplet, audit all nine."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import platform
import re
import struct
import subprocess
import time

import numpy as np

import angular
import pretrain as train
from pretrain_report import flattened
from screen import BASE, HEADS, digests, fields, save, sha256

require, load = train.require, train.load
ANGULAR = '6ea19c7168e07dc1c3c05ab80e4807cb65c07b11be04a774f75867db2763f8db'
BUILD = 'fd855a6eb936797c0f399bad29d1a4be005107833b9c5c2904ecbbb7d6ea3611'
PARSER = 'a18f36747e47ce214fce8e28dfe06e9be5651f5d3d75d0c3566f6b3efbfac947'
STATIONS = {'trillian': (86,42,'GSL'), 'leto': (89,43,'GLS'), 'leeloo': (89,44,'GSL')}
COUNTS = {'matpes':315276, 'omat24':1703885}
BALANCE = ('[Balance] low_head=matpes base=315276 eligible=132598 replay=65536 '
           'tail_head=omat24 protected=229325 other=438439')
REPLAY = Path(__file__).with_name('curated_draw.cpp')


def checked(path, expected):
    require(sha256(path)==expected,f'Changed {path}')
    return load(path)


def original(root):
    prev = root.parent/'loup-f3r-angular-e24'
    old = checked(prev/'results/angular_e24.json',ANGULAR)
    require(checked(root/'build.json',BUILD)==old['build'] and sha256(root/'source.tar')==old['build']['archive'],
            'Wrong pinned native build')
    require(sha256(root/'src86'/angular.GATE/'common/extxyz_dataset.hpp')==PARSER,'Wrong native parser')
    for sm,seed,_ in STATIONS.values():
        p = old['fits'][f'P-{seed}']['plan']
        require(sha256(Path(train.__file__))==p['pretrain'] and sha256(Path(angular.__file__))==p['runner'],
                'Archived dependency changed')
        require({t:sha256(root/f'src{sm}'/angular.GATE/'bin'/t) for t in angular.TARGETS}==p['binaries'],
                'Changed angular binary')
    return old


def inputs(root, manifest, arms):
    data = root.parent/'loup-f3r-curated-v1'
    def verify(path, item, count):
        require(item['path']==str(path) and item['frames']==count and path.stat().st_size==item['bytes']
                and sha256(path)==item['sha256'],f'Changed ordered data: {path}')
    if arms=='GSL':
        verify(data/'index.csv',manifest['index'],sum(COUNTS.values()))
    for arm in arms:
        for h in HEADS:
            verify(data/arm/f'{h}.xyz',manifest['variants'][arm][h],COUNTS[h])
    for path, digest in BASE['validation'].items():
        require(sha256(root.parent/path)==digest,'Validation changed')


def frozen(root, old):
    historic = old['fits']['P-42']['command']
    suffix = historic[historic.index('--valid-head'):historic.index('--head-weight')]
    require(suffix[-10:]==['--epoch-samples','1048576','--balance-low','matpes=65536',
                          '--protect-tail','omat24=229325','--batch','256','--epochs','24'], 'Bad E24 quotas')
    data = root.parent/'loup-f3r-curated-v1'
    return {arm:[*(t for h in HEADS for t in ('--train-head',f'{h}={data/arm/h}.xyz')),*suffix] for arm in 'GSL'}


def command(root, old, seed, arm):
    """Retain the signed P optimization tokens verbatim, not a second set of defaults."""
    previous = old['fits'][f'P-{seed}']['command']
    data = frozen(root,old)[arm]
    require(previous[previous.index('--valid-head'):previous.index('--head-weight')]==data[4:], 'Changed validation')
    sm = old['fits'][f'P-{seed}']['plan']['sm']
    trainer = root/f'src{sm}'/angular.GATE/'bin/loup_f_train'
    require(trainer.samefile(previous[0]),'Wrong trainer path')
    args = [str(trainer),*data]
    if arm=='G':
        return [*args,*previous[previous.index('--head-weight'):]]
    # Load mode strictly forbids architecture, head-weight and pair-noise flags.
    # Its --epochs must be explicit or this would be inference only.
    args.extend(['--load-ckpt',str(root/'runs'/f'G-{seed}'/'epoch-0.loupf')])
    for start,end in (('--eval-every','--pair-noise'),('--timing','--ordered'),
                      ('--soap-audit','--site-joint'),('--save-epochs','--angular-transport')):
        args.extend(previous[previous.index(start):previous.index(end)])
    return args


def header(path):
    """Hash the entire V42 configuration, including both standardization arrays."""
    with path.open('rb') as f:
        magic,version,size = struct.unpack('<8sII',f.read(16))
        require((magic,version)==(b'LOUPFV42',42),'Not V42')
        config = f.read(size)
        n,heads,*z = struct.unpack_from('<85i',config)
        require((n,heads)==(83,2) and len(set(z))==83 and min(z)>0 and max(z)<=89,'Invalid species')
        require(f.read(4)==struct.pack('<i',2),'Wrong checkpoint head count')
        for h in HEADS:
            entry = struct.pack('<I',len(h))+h.encode()+struct.pack('<d',1.)
            require(f.read(len(entry))==entry,'Head name, weight or order changed')
        require(f.read(4)==struct.pack('<i',166),'Wrong E0 count')
        e0 = f.read(166*8)
        require(np.isfinite(np.frombuffer(e0,dtype='<f8')).all(),'Invalid E0')
        require(f.read(4)==struct.pack('<i',angular.COUNT['P']) and
                f.tell()+16*angular.COUNT['P']==path.stat().st_size,'Wrong V42 dimensions')
    return dict(config_sha256=hashlib.sha256(config).hexdigest(),e0_sha256=hashlib.sha256(e0).hexdigest(),species=z)


def replay(root, seed, arm):
    with (root/'curated_draw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['seed'])==seed and r['arm']==arm]
    require(len(rows)==48,'Missing CPU exposure')
    atoms, out = 0, []
    for i in range(24):
        m,o = rows[2*i:2*i+2]
        require([m['head'],o['head']]==list(HEADS) and [int(m['frames']),int(o['frames'])]==[380812,667764]
                and int(m['epoch'])==int(o['epoch'])==i+1 and m['draw']==o['draw'] and m['uid_fnv']==o['uid_fnv'],
                'Bad replay order or quotas')
        atoms += int(m['atoms'])+int(o['atoms'])
        out.append((m['draw'],m['uid_fnv'],atoms))
    return out


def prepare(root, old, manifest_sha):
    data = root.parent/'loup-f3r-curated-v1'
    manifest = checked(data/'curation.json',manifest_sha)
    inputs(root,manifest,'GSL')
    cmd = ['g++','-std=c++17','-O3','-pthread','-D__host__=','-D__device__=','-D__forceinline__=inline',
           '-I'+str(root/'src86'/angular.GATE),str(REPLAY.resolve()),'-o',str(root/'curated_draw')]
    subprocess.run(cmd,check=True)
    with (root/'curated_draw.csv').open('xb') as f:
        run = subprocess.run([root/'curated_draw',data],stdout=f,stderr=subprocess.PIPE,text=True)
    print(run.stderr,flush=True)
    run.check_returncode()
    species = list(map(int,run.stderr.splitlines()[-1].split()))
    save(root/'frozen.json',frozen(root,old))
    commands = {}
    for _,seed,order in STATIONS.values():
        prior = root.parent/'loup-f3r-angular-e24/runs'/f'P-{seed}'/'epoch-0.loupf'
        require(sha256(prior)==old['fits'][f'P-{seed}']['initial'] and header(prior)['species']==species,
                'Changed vocabulary vs signed historical P')
        first = replay(root,seed,'G')
        for arm in order:
            require(replay(root,seed,arm)==first,'Unmatched index/UID/atom draw')
            commands[f'{arm}-{seed}'] = command(root,old,seed,arm)
    save(root/'prepared.json',dict(angular=ANGULAR,build=BUILD,curation=manifest_sha,species=species,
         frozen=sha256(root/'frozen.json'),runner=sha256(Path(__file__)),parser=PARSER,compile=cmd,
         compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
         audit_source=sha256(REPLAY),audit_binary=sha256(root/'curated_draw'),draw=sha256(root/'curated_draw.csv'),
         commands=commands))
    print('PREPARED',sha256(root/'prepared.json'))


def metrics(folder, arm):
    seed = int(folder.name.split('-')[1])
    require(arm in ('G','S','L') and folder.name==f'{arm}-{seed}','Wrong curated arm')
    root = folder.parents[1]
    text = (folder/'train.log').read_text()
    mode = '[Mode] fresh training' if arm=='G' else '[Mode] resume training from --load-ckpt (explicit --epochs 24)'
    require(all(t in text for t in (mode,BALANCE,'[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0','Config: S=83 heads=2 s1_kind=3 reg=1 p_dim=14',
        'params=722731 | train=2019161 valid=1024 test=0','[S2] Bond joint=0','[S2] Scalar joint=0',
        '[S1] Site joint=1','[S1] Angular transport=0','[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Checkpoint] Saved final.loupf [OK]')),'Wrong curated training or unfinished fit')
    require(('standardization_s=' in text)==(arm=='G') and ('[Init] radial pair noise fraction 0.1' in text)==(arm=='G'),
            'Wrong fresh vs load semantics')
    if arm!='G':
        source = folder.parent/f'G-{seed}'/'epoch-0.loupf'
        require(f'Loaded checkpoint {source} ' in text and sha256(source)==sha256(folder/'epoch-0.loupf'),
                'Changed G initialization on load')
    initial = header(folder/'epoch-0.loupf')
    require(initial==header(folder/'final.loupf') and initial['species']==load(root/'prepared.json')['species'],
            'Changed configuration, species or E0')
    init,terminal = (train.payload(folder/f,True) for f in ('epoch-0.loupf','final.loupf'))
    require(init['shared'][0]==init['shared'][1] and init['extra'][0]==init['extra'][1] and
            np.all(np.asarray(init['amplitudes'])==np.array([.2,-.2,.2,-.2],dtype=np.float32)) and
            all(init[k][i]!=terminal[k][i] for k in ('shared','extra') for i in range(2)), 'Inactive or incorrect V42')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in valid]==[(h,'512') for h in HEADS]*25 and
            all(0<=float(v)<math.inf for r in valid for v in r[1:4]),'Incomplete or invalid E/F/S')
    def heads(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in valid[2*i:2*i+2]}
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)],'Wrong checkpoint schedule')
    for i,w,d,(ep,loss),(draw,uid,atoms) in zip(range(1,25),fields(text,'Work'),fields(text,'Draw'),losses,
                                              replay(root,seed,arm),strict=True):
        row = {k:int(w[k]) for k in train.WORK}
        require(i==int(ep)==row['epoch']==int(d['epoch']) and d['hash']==draw and row['atoms']==atoms and
                row['structures']==i*train.DRAW and row['updates']==i*train.UPDATES and row['tail_edges']==0 and
                row['s1_edges']==row['s2_edges']>(curve[-1]['s1_edges'] if curve else 0) and
                (curve[-1]['train_s'] if curve else 0)<float(w['train_s'])<math.inf and 0<=float(loss)<math.inf,
                f'Wrong work or CPU draw at epoch {i}')
        row.update(draw=draw,uid_fnv=uid,loss=float(loss),train_s=float(w['train_s']),valid=heads(i))
        curve.append(row)
    return dict(init=init,terminal=terminal,header=initial,initial_valid=heads(0),curve=curve)


def plan(root, prior, prep, host, arm):
    sm, seed, order = STATIONS[host]
    p = prior['fits'][f'P-{seed}']['plan']
    require((p['host'],p['sm'])==(host,sm) and arm in order,'Wrong host or arm')
    return dict(p,arm=arm,runner=prep['runner'],curation=prep['curation'],prepared=sha256(root/'prepared.json'),
                frozen=prep['frozen'])


def paired(first, record):
    train.compare(first,record)
    require(first['header']==record['header'] and first['init']==record['init'],'Initialization mismatch')
    # Rounded FP32 evaluations can differ by one last digit across atomic reductions.
    require(all(abs(first['initial_valid'][h][k]-record['initial_valid'][h][k])<=(.0011 if k=='S' else .0101)
                for h in HEADS for k in 'EFS'),'Initial VALID disagreement')


def fit(root, old, prep, manifest):
    host = platform.node().split('.')[0]
    _,seed,order = STATIONS[host]
    first = None
    for arm in order:
        inputs(root,manifest,arm)
        folder = root/'runs'/f'{arm}-{seed}'
        p = plan(root,old,prep,host,arm)
        gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap',
                                       '--format=csv,noheader'],text=True).strip()
        require(p['gpu']==gpu,'Not the signed P device')
        cmd = prep['commands'][folder.name]
        if arm!='G':
            g = root/'runs'/f'G-{seed}'
            require(sha256(g/'epoch-0.loupf')==load(g/'fit.json')['files']['epoch-0.loupf'],'Unverified G anchor')
        folder.mkdir()
        save(folder/'plan.json',p)
        save(folder/'command.json',cmd)
        print('LAUNCH',folder,flush=True)
        start = time.perf_counter()
        with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
            subprocess.run(['stdbuf','-oL',*cmd],cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-start
        record = metrics(folder,arm)
        if first:
            paired(first,record)
        else:
            first = record
        files = digests(folder)
        require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
                files['epoch-24.loupf']==files['final.loupf'],'Missing epoch or terminal mismatch')
        save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf']))
        (folder/'fit.tmp').replace(folder/'fit.json')
        print('READY',folder/'final.loupf',files['final.loupf'],wall,flush=True)


def report(root, old, prep, manifest):
    inputs(root,manifest,'GSL')
    fits,rows = {},[]
    for host,(_,seed,order) in STATIONS.items():
        first = None
        for arm in order:
            folder = root/'runs'/f'{arm}-{seed}'
            p,cmd,receipt = [load(folder/f'{x}.json') for x in ('plan','command','fit')]
            require(p==plan(root,old,prep,host,arm) and cmd==prep['commands'][folder.name],'Wrong plan or recipe')
            files = receipt['files']
            names = {f'epoch-{i}.loupf' for i in range(25)}
            names.update(('final.loupf','plan.json','command.json','train.log','train.stderr'))
            require(set(files)==names and all(files[k]==sha256(folder/k) for k in files) and
                    files['epoch-24.loupf']==files['final.loupf']==receipt['final'],'Changed fit artifacts')
            record = metrics(folder,arm)
            if first:
                paired(first,record)
            else:
                first = record
            require(receipt['wall_s']>=record['curve'][-1]['train_s'],'Train exceeds wall')
            for row in record['curve']:
                rows.append(dict(arm=arm,seed=seed,host=host,**{k:v for k,v in row.items() if k!='valid'},
                                 **flattened(row['valid']),checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
            fits[folder.name] = dict(plan=p,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
                log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],
                **{k:v for k,v in record.items() if k!='curve'})
    require(len({r['header']['e0_sha256'] for r in fits.values()})==1,'E0 differs across seeds')
    out = root/'results'
    out.mkdir()
    table = out/'curated_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(table.with_suffix('.json'),dict(scope='G/S/L E24, final EMA; internal VALID only.',root=str(root),
         build=old['build'],prepared=sha256(root/'prepared.json'),curation=prep['curation'],draw=prep['draw'],
         historical_angular=ANGULAR,order=STATIONS,table_sha256=sha256(table),fits=fits))
    print('SIGNED',sha256(table.with_suffix('.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','fit','report'])
    cli.add_argument('root',type=Path)
    cli.add_argument('sha256',help='Approved curation.json digest for prepare; prepared.json digest otherwise')
    args = cli.parse_args()
    root = args.root.resolve()
    old = original(root)
    if args.action=='prepare':
        prepare(root,old,args.sha256)
        return
    prep = checked(root/'prepared.json',args.sha256)
    manifest = checked(root.parent/'loup-f3r-curated-v1/curation.json',prep['curation'])
    require(prep['angular']==ANGULAR and prep['build']==BUILD and prep['parser']==PARSER and
            prep['runner']==sha256(Path(__file__)) and prep['audit_source']==sha256(REPLAY) and
            prep['audit_binary']==sha256(root/'curated_draw') and prep['draw']==sha256(root/'curated_draw.csv') and
            checked(root/'frozen.json',prep['frozen'])==frozen(root,old),'Changed preparation')
    require(prep['commands']=={f'{arm}-{seed}':command(root,old,seed,arm) for _,seed,order in STATIONS.values()
                                for arm in order},'Wrong signed recipe')
    (fit if args.action=='fit' else report)(root,old,prep,manifest)


if __name__=='__main__':
    main()
