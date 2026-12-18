#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One V45 T fit per seed. The signed V42/V44 arms stay read-only."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
import platform
import re
import struct
import subprocess
import tarfile
import time

import numpy as np

import rotate as r
from rotate import HEADS, STATIONS, digests, fields, g, pre, require, save, sha256, sp

PRIOR = '02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5'
B = r.WIDTH['B']
MIX = B+83*8*34
COUNT = MIX+64*80
ROLES = ('x','Q','R','O','H','s')
WORK = (*g.train.WORK,'draw','uid_fnv','parent_fnv','low_fnv','slot_fnv')


def reference(root):
    prior = root.parent/'loup-f3r-rotate-e24'
    signed = g.checked(prior/'results/rotate_e24.json',PRIOR)
    require(sha256(prior/'results/rotate_e24.csv')==signed['table_sha256'],'Changed historical clocks')
    return prior,signed


def base(root,signed,seed):
    path = root.parent/'loup-f3r-rotate-e24/runs'/f'BT-{seed}'/'epoch-0.loupf'
    require(sha256(path)==signed['fits'][f'BT-{seed}']['initial'],'Changed BT initialization')
    return path


def model(path,bt,initial):
    """Normalize only the count and appended flags. Keep the two B rows distinct."""
    with bt.open('rb') as ref, path.open('rb') as source:
        require(ref.read(16)==struct.pack('<8sII',b'LOUPFV44',44,2608) and
                source.read(16)==struct.pack('<8sII',b'LOUPFV45',45,2616),'Wrong B/C layouts')
        cfg = bytearray(ref.read(2608))
        require(struct.unpack_from('<I',cfg,2316)==(B,),'Wrong B width')
        struct.pack_into('<I',cfg,2316,COUNT)
        require(source.read(2608)==cfg and struct.unpack('<I4x',source.read(8))==(1,),
                'Changed BT settings or high branch disabled')
        n = bt.stat().st_size-ref.tell()-16*B-4
        require(source.read(n)==ref.read(n) and source.read(4)==struct.pack('<I',COUNT) and
                path.stat().st_size==source.tell()+16*COUNT,'Changed heads, E0 or width')
        offset = source.tell()
    w = np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(2,COUNT))
    require(np.isfinite(w).all(),'Nonfinite V45 checkpoint')
    if initial:
        old = np.memmap(bt,mode='r',dtype='<f8',offset=bt.stat().st_size-16*B,shape=(2,B))
        require(np.array_equal(w[:,:B].view('<u8'),old.view('<u8')) and
                np.array_equal(w[0,B:],w[1,B:]) and not w[:,MIX:].any(),'Wrong lift, initial EMA or output')
    else:
        require(np.any(w[:,MIX:].reshape(2,64,80)!=0,axis=2).all(),'Inactive high mixer row')
    parts = dict(prefix=w[:,:r.N],site=w[:,g.train.N:r.N],ace=w[:,r.N:r.ACE],
                 mixer=w[:,r.ACE:B],bt=w[:,:B],high_mixer=w[:,MIX:])
    high = w[:,B:MIX].reshape(2,83*8,34)
    for key,block in zip(ROLES,np.split(high,[6,12,18,22,24],axis=2),strict=True):
        require(np.any(block!=0,axis=2).all(),f'Empty high projection: {key}')
        parts['high_'+key] = block
    return {k:[hashlib.sha256(np.ascontiguousarray(row)).hexdigest() for row in a] for k,a in parts.items()}


def engagement(folder,bt):
    start,end = model(folder/'epoch-0.loupf',bt,True),model(folder/'final.loupf',bt,False)
    require(all(start[k][i]!=end[k][i] for k in start for i in range(2)),f'Inactive live or EMA block in {folder}')
    return start,end


def lift_gate(root,digest,candidate,starts,signed):
    """Check all independent matched E/F/virial/stress controls, not just a rounded headline."""
    audit = g.checked(root.parent/'loup-f3r-check/high45/lift.json',digest)
    require(audit['pass'] is True and audit['source']==candidate and
            audit['thresholds']==dict.fromkeys('EFWS',1e-11) and
            audit['units']==dict(E='eV',F='eV/A',W='eV',S='eV/A^3'),'Different numerical gate or source')
    for seed,_ in STATIONS.values():
        item = audit['seeds'][str(seed)]
        cases = item['cases']
        require(item['B']==signed['fits'][f'BT-{seed}']['initial'] and item['C']==starts[str(seed)] and
                [(v['seed'],v['cell'],v['close']) for v in cases]==
                [(seed,i,c) for i in range(3) for c in (0,1)],'Wrong initial pair or lift fixtures')
        for k in 'EFWS':
            require(all(0<=v[k]<1e-11 for v in cases) and max(v[k] for v in cases)==item[k],
                    f'Non-roundoff {k} lift at seed {seed}')
        gradients = item['gradients']
        require([(v['seed'],v['component']) for v in gradients]==[(seed,k) for k in 'EFS'] and
                all(v['chemistry']==0 and 0<abs(v['mixer'])<math.inf for v in gradients),'Wrong mixer activation')


def package(root,pin,sums,independent,proof,signed):
    pkg = root.parent/'loup-f3r-kernel/backbone45'
    archive = root/'source.tar'
    require(archive.samefile(pkg/'source.tar') and sha256(pkg/'sha256sums')==sums,'Wrong native package')
    hashes = {k:v for v,k in (row.split() for row in (pkg/'sha256sums').read_text().splitlines())}
    with tarfile.open(archive,'r:') as tar:
        require(re.fullmatch('[a-f0-9]{40}',pin) and tar.pax_headers.get('comment')==pin,'Wrong V45 source')
    builds = {}
    for sm in (86,89):
        src = root/f'src{sm}'
        require(src.samefile(pkg/src.name) and all(sha256(src/pre.GATE/k)==v for k,v in proof['headers'].items()),
                'Wrong V45 tree or native TRAIN parser')
        paths = [pre.GATE/'bin'/k for k in g.angular.TARGETS]+[Path(f'build/loup_f_md/sm_{sm}/loup_f_md')]
        files = {path.name:sha256(src/path) for path in paths}
        require(all(files[path.name]==hashes[(Path(src.name)/path).as_posix()] for path in paths),'Changed native binaries')
        md = files.pop('loup_f_md')
        builds[str(sm)] = dict(binaries=files,md=md)
    lift = g.checked(pkg/'qa/lift.json',hashes['qa/lift.json'])
    for seed,_ in STATIONS.values():
        item = lift[str(seed)]
        folder = pkg/'qa'/('C' if seed==42 else f'seed{seed}')
        require(item['prefix'] is True and item['roundoff'] is True and item['min_row_moved']>0 and
                item['numerics_sha256']==independent and item['parent']==signed['fits'][f'BT-{seed}']['initial'] and
                len(item['role_moved'])==len(ROLES) and min(item['role_moved'])>0 and
                item['epoch0']==sha256(folder/'epoch-0.loupf') and item['final']==sha256(folder/'final.loupf'),
                f'Failed native lift or role controls: {seed}')
        engagement(folder,base(root,signed,seed))
    starts = {s:row['epoch0'] for s,row in lift.items()}
    lift_gate(root,independent,hashes['candidate.tar'],starts,signed)
    return dict(pin=pin,archive=sha256(archive),package=str(pkg),sha256sums=sums,builds=builds,
                lift=hashes['qa/lift.json'],independent=independent,starts=starts)


def configuration(root,pin,sums,independent):
    require(root.name=='loup-f3r-ct-e24','Use a separate CT release')
    prior,signed = reference(root)
    _,manifest,_,old = pre.approved(prior,signed['prepared'])
    require(old['runner']==sha256(Path(r.__file__)) and old['preflight']==sha256(Path(pre.__file__)) and
            (root/'rotate_draw.csv').samefile(prior/'rotate_draw.csv'),'Changed release reader or TRAIN draws')
    proof = g.checked(root.parent/pre.cpu.ROOT/'proof.json',old['proof'])
    info = package(root,pin,sums,independent,proof,signed)
    commands = {}
    for seed,_ in STATIONS.values():
        bt,rt = (signed['fits'][f'{arm}-{seed}'] for arm in ('BT','RT'))
        require(bt['command']==[*rt['command'],'--ace-backbone','1'] and bt['command']==old['commands'][f'BT-{seed}']
                and bt['plan']['gpu']==rt['plan']['gpu'],'Different reference optimizers or GPUs')
        exe = root/Path(bt['command'][0]).relative_to(prior)
        commands[f'CT-{seed}'] = [str(exe),*bt['command'][1:],'--ace-high','1']
    frozen = g.checked(prior/'frozen.json',old['frozen'])
    frozen.update(backbone='C',orders={h:['CT'] for h in STATIONS})
    meta = dict(old,backbone='C',prior=PRIOR,commands=commands,rotation=old['runner'],runner=sha256(Path(__file__)))
    return signed,manifest,info,frozen,meta


def plan(root,signed,info,p,seed):
    ref = signed['fits'][f'BT-{seed}']['plan']
    return dict(ref,md=info['pin'],source=info['archive'],architecture='C',arm='CT',
                binaries=info['builds'][str(ref['sm'])]['binaries'],prepared=sha256(root/'prepared.json'),
                prior=PRIOR,start=info['starts'][str(seed)],**{k:p[k] for k in ('runner','rotation','frozen','build')})


def controls(root,signed,seed):
    records = {}
    for arm in ('RT','BT'):
        name = f'{arm}-{seed}'
        item = signed['fits'][name]
        folder = root.parent/'loup-f3r-rotate-e24/runs'/name
        receipt = g.checked(folder/'fit.json',item['fit_sha256'])
        require(all(sha256(folder/k)==receipt['files'][k] for k in
                    ('plan.json','train.log','command.json','epoch-0.loupf','final.loupf')),'Changed historical arm')
        records[arm] = r.metrics(folder,arm)
    r.paired(records['RT'],records['BT'])
    return records


def read_record(folder,signed,bt):
    root = folder.parents[1]
    cfg = sp.load(folder/'plan.json')
    seed = cfg['seed']
    require(folder.name==f'CT-{seed}' and cfg['arm']=='CT' and cfg['prior']==PRIOR and
            cfg['initial_G']==sha256(r.anchor(root,seed)) and cfg['start']==sha256(folder/'epoch-0.loupf'),
            'Changed C initialization')
    init,terminal = engagement(folder,base(root,signed,seed))
    text = (folder/'train.log').read_text()
    require(all(token in text for token in (g.BALANCE, f'Loaded checkpoint {r.anchor(root,seed)} ',
        '[Mode] resume training from --load-ckpt (explicit --epochs 24)',
        f'params={COUNT} | train=5000000 valid=1024 test=0','[S1] Site joint=1','[S1] Angular transport=0',
        '[S2] Bond joint=0','[S2] Scalar joint=0','[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0','[Checkpoint] Saved final.loupf [OK]',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Parent] mode=rotate anchor=1474560 parents=1474556 eligible=4137311 excluded=318088 period=24')) and
        'standardization_s=' not in text and all(re.findall(rf'^\[S1\] ACE {k}=(\d+)$',text,re.M)==['1']
        for k in ('backbone','high')),'Wrong C trainer, exposure or optimizer')
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)],'Wrong C snapshots')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(v[0],v[4]) for v in valid]==[(h,'512') for h in HEADS]*25 and
            all(0<=float(x)<math.inf for v in valid for x in v[1:4]),'Missing or nonfinite C monitor')
    def heads(i):
        return {v[0]:dict(zip('EFS',map(float,v[1:4]))) for v in valid[2*i:2*i+2]}
    start = heads(0)
    require(all(abs(start[h][k]-bt['initial_valid'][h][k])<=(.0011 if k=='S' else .0101)
                for h in HEADS for k in 'EFS'),'Initial C VALID diverges from BT')
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for ref,w,d,p,(epoch,loss) in zip(bt['curve'],fields(text,'Work'),fields(text,'Draw'),
                                     fields(text,'ParentDraw'),losses,strict=True):
        i = ref['epoch']
        seconds = float(w['train_s'])
        require(all(int(w[k])==ref[k] for k in g.train.WORK) and int(d['epoch'])==int(p['epoch'])==int(epoch)==i
                and d['hash']==ref['draw'] and p['parent']==ref['parent_fnv'] and 0<=float(loss)<math.inf
                and (curve[-1]['train_s'] if curve else 0)<seconds<math.inf,f'Wrong native C draw or clock {i}')
        curve.append(dict(**{k:ref[k] for k in WORK},loss=float(loss),train_s=seconds,valid=heads(i)))
    record = dict(header=bt['header'],init=init,terminal=terminal,initial_valid=start,curve=curve)
    r.paired(bt,record)
    return record


def metrics(folder,arm):
    require(arm=='CT','Not the V45 study')
    root = folder.parents[1]
    _,signed = reference(root)
    refs = controls(root,signed,int(folder.name.split('-')[1]))
    return read_record(folder,signed,refs['BT'])


def fit(root,signed,manifest,info,p):
    host = platform.node().split('.')[0]
    seed,_ = STATIONS[host]
    folder = root/'runs'/f'CT-{seed}'
    spec = plan(root,signed,info,p,seed)
    cmd = p['commands'][folder.name]
    stamp = r.stamps(root,manifest)
    sp.verify_data(root,manifest)
    require(spec['host']==host and sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'] and
            sha256(r.anchor(root,seed))==spec['initial_G'] and stamp==r.stamps(root,manifest),'Wrong host, G or trainer')
    memory = r.scale.hardware(spec,p['capacity'])
    folder.mkdir()
    save(folder/'plan.json',spec)
    save(folder/'command.json',cmd)
    print('LAUNCH',folder,flush=True)
    start = time.perf_counter()
    with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
        subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                       cwd=folder,stdout=out,stderr=err,check=True)
    wall = time.perf_counter()-start
    require(stamp==r.stamps(root,manifest),'Inputs changed during fit')
    record = metrics(folder,'CT')
    files = digests(folder)
    require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
            files['epoch-24.loupf']==files['final.loupf'],'Missing epoch or terminal mismatch')
    memory['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory,inputs=stamp))
    (folder/'fit.tmp').replace(folder/'fit.json')
    print('READY',folder/'final.loupf',files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def report(root,signed,manifest,info,p):
    sp.verify_data(root,manifest)
    rows,fits,budgets,matched = [],{},{},{}
    for host,(seed,_) in STATIONS.items():
        folder = root/'runs'/f'CT-{seed}'
        spec,cmd,receipt = [sp.load(folder/f'{x}.json') for x in ('plan','command','fit')]
        files,mem = receipt['files'],receipt['memory']
        require(spec==plan(root,signed,info,p,seed) and cmd==p['commands'][folder.name] and
                receipt['final']==files['final.loupf']==files['epoch-24.loupf'] and
                all(sha256(folder/k)==v for k,v in files.items()),'Changed CT proof')
        refs = controls(root,signed,seed)
        record = read_record(folder,signed,refs['BT'])
        require(receipt['wall_s']>=record['curve'][-1]['train_s'] and mem['peak_kib']==int((folder/'peak_kib').read_text())>0
                and mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                mem['gpu_free_mib']>=14336 and mem['util_pct']<5,'Unverified time or memory')
        curves = {k:v['curve'] for k,v in dict(refs,CT=record).items()}
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        matched[seed] = r.scale.matched(curves,budgets[seed])
        print('BUDGET',seed,budgets[seed],matched[seed],flush=True)
        fits[folder.name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
            log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,
            **{k:v for k,v in record.items() if k!='curve'})
        for row in record['curve']:
            rows.append(dict(arm='CT',architecture='C',mode='T',seed=seed,host=host,
                **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
    out = root/'results'
    out.mkdir()
    table = out/'ct_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(out/'ct_e24.json',dict(scope='CT only. RT and BT from signed E24. Internal VALID only.',root=str(root),
        build=info,prepared=sha256(root/'prepared.json'),table_sha256=sha256(table),fits=fits,matched_time=matched,
        budget_s=budgets,**{k:p[k] for k in ('epochs','backbone','prior','control','release','boundary','proof',
                                             'draw','uptake','hist','curation')}))
    print('SIGNED',sha256(out/'ct_e24.json'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation',required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('root',type=Path)
    prepare.add_argument('native_pin')
    prepare.add_argument('package_sha256')
    prepare.add_argument('independent_lift_sha256')
    for action in ('fit','report'):
        parser = sub.add_parser(action)
        parser.add_argument('root',type=Path)
        parser.add_argument('prepared_sha256')
    args = cli.parse_args()
    root = args.root.resolve()
    if args.operation=='prepare':
        signed,manifest,info,frozen,p = configuration(root,args.native_pin,args.package_sha256,args.independent_lift_sha256)
        sp.verify_data(root,manifest)
        for seed,_ in STATIONS.values():
            controls(root,signed,seed)
        save(root/'build.json',info)
        save(root/'frozen.json',frozen)
        save(root/'prepared.json',dict(p,build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json')))
        print('PREPARED',sha256(root/'prepared.json'))
    else:
        p = g.checked(root/'prepared.json',args.prepared_sha256)
        build = g.checked(root/'build.json',p['build'])
        signed,manifest,info,frozen,expected = configuration(root,build['pin'],build['sha256sums'],build['independent'])
        require(info==build and frozen==g.checked(root/'frozen.json',p['frozen']) and
                p==dict(expected,build=p['build'],frozen=p['frozen']),'Changed CT admission')
        (fit if args.operation=='fit' else report)(root,signed,manifest,info,p)


if __name__=='__main__':
    main()
