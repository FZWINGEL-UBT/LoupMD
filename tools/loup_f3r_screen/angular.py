#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fresh B0/P/Q E24 triplets. One pinned archive, one guarded host per seed."""

import argparse
import csv
import hashlib
from pathlib import Path
import platform
import re
import struct
import subprocess
import tarfile
import time

import numpy as np

import pretrain as train
from pretrain_report import flattened
from screen import HEADS, digests, fields, freeze, run, save, sha256

STATIONS = {'trillian': (86,42,('B0','P','Q')), 'leto': (89,43,('P','Q','B0')),
            'leeloo': (89,44,('Q','B0','P'))}
GATE = Path('tools/loup_f_gate1')
TARGETS = ('loup_f_train','loup_f_forces')
COUNT = {'B0':train.N, 'P':train.N+964, 'Q':train.N+83*2*20+16}
require = train.require


def build(root, pin):
    archive = root/'source.tar'
    builds = {}
    for sm in (86,89):
        src = root/f'src{sm}'
        src.mkdir()
        with tarfile.open(archive, 'r:') as tar:
            require(re.fullmatch('[0-9a-f]{40}',pin) and tar.pax_headers.get('comment') == pin,'Wrong native pin')
            for entry in tar:
                require((entry.isfile() or entry.isdir()) and '/bin/' not in entry.name,
                        'Unexpected native archive member')
                tar.extract(entry,path=src,filter='data')
        require((src/GATE/'angular.cuh').is_file(), 'Missing angular kernel')
        command = ['make','-C',str(src/GATE),'-j2',f'ARCH=sm_{sm}',*['bin/'+t for t in TARGETS]]
        log = f'build{sm}.log'
        run(root,command,log)
        builds[str(sm)] = dict(make=command,log=sha256(root/log),stderr=sha256(root/(log+'.stderr')),
                               binaries={name:sha256(src/GATE/'bin'/name) for name in TARGETS})
    save(root/'build.json',dict(pin=pin,archive=sha256(archive),builds=builds))


def payload(path, arm):
    if arm != 'Q':
        require(arm in ('B0','P'), 'Unknown architecture')
        return train.payload(path,arm=='P')
    count = COUNT[arm]
    offset = path.stat().st_size - 16*count
    with path.open('rb') as f:
        require(f.read(12)==struct.pack('<8sI',b'LOUPFV43',43), 'Wrong angular version')
        f.seek(offset-4)
        require(struct.unpack('<i',f.read(4))[0]==count, 'Wrong angular width')
    weights = np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(2,count))
    require(np.isfinite(weights).all(), 'Nonfinite angular checkpoint')
    suffix = weights[:,train.N:]
    rows = suffix[:,:-16].reshape(2,83,2,20)
    if path.name == 'epoch-0.loupf':
        gains = np.array([[.15,.075,-.075,.15],[-.075,.15,.15,.075]],dtype=np.float32)
        radial = [1,.5,1.25,-.25,1,-.5,1.25,.25,1,-.5,-1.25,.25,1,.5,1.25,-.25]
        require(np.all(rows[:,:,:,16:]==gains) and np.all(suffix[:,-16:]==radial),
                'Wrong initial angular gains or radial functions')
    # Keep compact EMA evidence for each direction without storing the arrays.
    blocks = {}
    for rank in range(2):
        for name,block in (('roles',rows[1,:,rank,:16]),('gains',rows[1,:,rank,16:])):
            digest = hashlib.sha256()
            for row in block:
                digest.update(row)
            blocks[f'{name}{rank}'] = digest.hexdigest()
        blocks[f'radial{rank}'] = hashlib.sha256(suffix[1,-16:].reshape(2,8)[rank]).hexdigest()
    return dict(shared=[hashlib.sha256(row[:train.N]).hexdigest() for row in weights],
                extra=[hashlib.sha256(row).hexdigest() for row in suffix],ema_blocks=blocks)


def metrics(folder, arm):
    text = (folder/'train.log').read_text()
    require(re.findall(r'^\[S1\] Angular transport=(\d+)$',text,re.M)==[str(int(arm=='Q'))],
            'Wrong angular activation')
    if arm in ('B0','P'):
        return train.metrics(folder,arm)
    require(all(t in text for t in (
        '[Mode] fresh training', '[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0',
        '[Balance] low_head=matpes base=315282 eligible=132602 replay=65536 tail_head=omat24 protected=229325 other=438433',
        f'params={COUNT[arm]} | train=2019167 valid=1024 test=0',
        '[S2] Bond joint=0', '[S2] Scalar joint=0', '[S1] Site joint=0',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Checkpoint] Saved final.loupf [OK]')), 'Incorrect angular recipe or incomplete fit')
    init, terminal = (payload(folder/f,arm) for f in ('epoch-0.loupf','final.loupf'))
    for name,value in init['ema_blocks'].items():
        require(terminal['ema_blocks'][name]!=value, f'Inactive angular EMA: {name}')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in valid]==[(h,'512') for h in HEADS]*25,'Missing or misordered validation')
    def heads(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in valid[2*i:2*i+2]}
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for i,w,d,(e,loss) in zip(range(1,25),fields(text,'Work'),fields(text,'Draw'),losses,strict=True):
        row = {k:int(w[k]) for k in train.WORK}
        require(i==int(e)==int(d['epoch'])==row['epoch'] and i*train.UPDATES==row['updates'] and
                i*train.DRAW==row['structures'] and float(w['train_s']) > (curve[-1]['train_s'] if curve else 0),
                'Invalid epoch order, clock or exposure')
        row.update(draw=d['hash'],train_s=float(w['train_s']),loss=float(loss),valid=heads(i))
        curve.append(row)
    return dict(init=init,terminal=terminal,initial_valid=heads(0),curve=curve)


def command(root, sm, seed, arm, data):
    trainer = root/f'src{sm}'/GATE/'bin/loup_f_train'
    cmd = train.recipe(root.parent,trainer,arm,seed,data)
    old = train.reference()[0][f'{"P" if arm=="P" else "B0"}-{seed}']
    require(cmd[1:]==old['command'][1:], 'Changed frozen recipe')
    return [*cmd,'--angular-transport',str(int(arm=='Q'))]


def check_exposure(record, seed):
    # Compare every arm to the historical B0 draw stream, not just to each other.
    old, table = train.reference()
    with table.open() as f:
        baseline = [r for r in csv.DictReader(f) if r['arm']=='B0' and int(r['seed'])==seed]
    require(all(str(row[k])==ref[k] for row,ref in zip(record['curve'],baseline,strict=True)
                for k in (*train.WORK,'draw')), 'Changed E24 exposure')
    return record['init']['shared']==old[f'B0-{seed}']['init']['shared']


def plan(root, info, host, arm, gpu):
    sm, seed, order = STATIONS[host]
    require(gpu.endswith(f'8.{sm%10}') and arm in order, 'Wrong workstation')
    binaries = {name:sha256(root/f'src{sm}'/GATE/'bin'/name) for name in TARGETS}
    require(binaries==info['builds'][str(sm)]['binaries'], 'Changed binaries')
    return dict(md=info['pin'],source=info['archive'],host=host,gpu=gpu,sm=sm,seed=seed,arm=arm,
                binaries=binaries,frozen=sha256(root/'frozen.json'),runner=sha256(Path(__file__)),
                pretrain=sha256(Path(train.__file__)))


def fit(root, info):
    host = platform.node().split('.')[0]
    sm,seed,order = STATIONS[host]
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap',
                                   '--format=csv,noheader'],text=True).strip()
    first = None
    for arm in order:
        data = freeze('args',str(root.parent))
        require(data==train.load(root/'frozen.json'), 'Changed TRAIN or validation recipe')
        cmd = command(root,sm,seed,arm,data)
        folder = root/'runs'/f'{arm}-{seed}'
        folder.mkdir()
        save(folder/'plan.json',plan(root,info,host,arm,gpu))
        save(folder/'command.json',cmd)
        print('LAUNCH',folder,flush=True)
        start = time.perf_counter()
        with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
            subprocess.run(['stdbuf','-oL',*cmd],cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-start
        record = metrics(folder,arm)
        matched_prior = check_exposure(record,seed)
        if first:
            train.compare(first,record)
        else:
            first = record
        files = digests(folder)
        require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
                files['epoch-24.loupf']==files['final.loupf'], 'Missing epoch or terminal mismatch')
        save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf'],
                                   shared_init_matches_prior=matched_prior))
        (folder/'fit.tmp').replace(folder/'fit.json')
        print('READY',folder/'final.loupf',files['final.loupf'],wall,flush=True)


def report(root, info, out):
    data = freeze('args',str(root.parent))
    require(data==train.load(root/'frozen.json'), 'Changed frozen inputs')
    rows, fits, reached = [], {}, {}
    for host,(sm,seed,order) in STATIONS.items():
        records = {}
        for arm in order:
            folder = root/'runs'/f'{arm}-{seed}'
            p,cmd,receipt = [train.load(folder/f'{x}.json') for x in ('plan','command','fit')]
            require(p==plan(root,info,host,arm,p['gpu']) and cmd==command(root,sm,seed,arm,data),
                    'Wrong command or build')
            files = receipt['files']
            names = {f'epoch-{i}.loupf' for i in range(25)}
            names.update(('final.loupf','plan.json','command.json','train.log','train.stderr'))
            require(set(files)==names and all(files[k]==sha256(folder/k) for k in files) and
                    files['epoch-24.loupf']==files['final.loupf']==receipt['final'], 'Changed fit artifacts')
            r = records[arm] = metrics(folder,arm)
            require(receipt['wall_s']>=r['curve'][-1]['train_s'], 'Train exceeds wall')
            require(receipt['shared_init_matches_prior']==check_exposure(r,seed),'Changed historical init comparison')
            fits[folder.name] = dict(plan=p,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
                log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],
                init=r['init'],terminal=r['terminal'],initial_valid=r['initial_valid'],
                shared_init_matches_prior=receipt['shared_init_matches_prior'])
            for row in r['curve']:
                rows.append(dict(arm=arm,seed=seed,host=host,**{k:v for k,v in row.items() if k!='valid'},
                                 **flattened(row['valid']),checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
            print(folder.name,r['curve'][-1]['train_s'],receipt['wall_s'],receipt['final'],r['curve'][-1]['valid'])
        require(len({fits[f'{a}-{seed}']['plan']['gpu'] for a in order})==1,'Different paired devices')
        q = records['Q']['curve']
        reached[seed] = {}
        for arm in ('B0','P'):
            train.compare(records[arm],records['Q'])
            budget = records[arm]['curve'][-1]['train_s']
            reached[seed][arm] = dict(train_s=budget,Q_train_s=q[-1]['train_s'],ratio=q[-1]['train_s']/budget,
                last_Q_epoch_within_budget=max((r['epoch'] for r in q if r['train_s']<=budget),default=None))
    out.mkdir(parents=True,exist_ok=True)
    table = out/'angular_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(table.with_suffix('.json'),dict(scope='E24 angular triplets, final EMA. Internal validation only.',
         root=str(root),build=info,e24_receipt_sha256=train.E24_RECEIPT,table_sha256=sha256(table),fits=fits,reached=reached))
    print(reached)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('build','fit','report'))
    cli.add_argument('root',type=Path)
    cli.add_argument('--pin',required=True)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.stage=='build':
        build(root,args.pin)
        return
    info = train.load(root/'build.json')
    require(info['pin']==args.pin and info['archive']==sha256(root/'source.tar'),'Wrong pinned build')
    if args.stage=='fit':
        fit(root,info)
    else:
        report(root,info,args.out or root/'results')


if __name__ == '__main__':
    main()
