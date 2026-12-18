#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One host per seed. E24 factorial and H72 diagnostic are distinct fresh campaigns."""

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

import scale
import rotate_preflight as pre
from rotate_preflight import STATIONS, MODES, cpu, g, sp, require, save, sha256
from screen import HEADS, digests, fields

N = g.angular.COUNT['P']
ACE = N+83*16*34
WIDTH = {'R':N,'B':ACE+128*80}


def anchor(root,seed):
    return root.parent/sp.G_ARCHIVE/'runs'/f'G-{seed}'/'epoch-0.loupf'


def model(path,source,architecture,initial):
    """Only V44's width and appended flags may differ from the V42 configuration."""
    rich = architecture=='B'
    count = WIDTH[architecture]
    version = 44 if rich else 42
    header = g.header(source)
    with source.open('rb') as ref, path.open('rb') as f:
        require(ref.read(16)==struct.pack('<8sII',b'LOUPFV42',42,2592),'Wrong G format')
        require(f.read(16)==struct.pack('<8sII',f'LOUPFV{version}'.encode(),version,2592+16*rich),'Wrong arm format')
        cfg = bytearray(ref.read(2592))
        require(struct.unpack_from('<I',cfg,2316)==(N,),'Wrong V42 parameter offset')
        struct.pack_into('<I',cfg,2316,count)
        require(f.read(2592)==cfg,'Changed species, head, offset or standardization')
        if rich:
            require(struct.unpack('<I4xI4x',f.read(16))==(0,1),'Wrong ACE configuration')
        meta = source.stat().st_size-ref.tell()-16*N-4
        require(f.read(meta)==ref.read(meta) and f.read(4)==struct.pack('<i',count) and
                path.stat().st_size==f.tell()+16*count,'Changed heads, E0 or dimensions')
        offset = f.tell()
    w = np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(2,count))
    require(np.isfinite(w).all(),'Nonfinite checkpoint')
    def hashes(rows):
        return [hashlib.sha256(row).hexdigest() for row in rows]
    result = dict(prefix=hashes(w[:,:N]),site=hashes(w[:,g.train.N:N]))
    if initial:
        original = np.memmap(source,mode='r',dtype='<f8',offset=source.stat().st_size-16*N,shape=(2,N))
        require(result['prefix']==hashes(original),'Changed live or EMA G prefix')
    if rich:
        blocks = w[:,N:ACE].reshape(2,83*16,34)
        mixer = w[:,ACE:]
        if initial:
            require(np.array_equal(w[0,N:],w[1,N:]) and not mixer.any(),'Nonzero initial ACE output or mismatched EMA')
        else:
            require(all(row.any() for row in mixer),'Inactive product mixer')
        result['mixer']=hashes(mixer)
        for k,a,b in [('x',0,6),('y',6,12),('Q',12,18),('R',18,24),('gate',24,34)]:
            part = blocks[:,:,a:b]
            require(np.all(np.any(part!=0,axis=2)),f'Empty ACE projection: {k}')
            result[k]=hashes(np.ascontiguousarray(part))
    return header,result


def metrics(folder,arm):
    root = folder.parents[1]
    cfg = sp.load(folder/'plan.json')
    mode,arch = cfg['mode'],cfg['architecture']
    seed,epochs = cfg['seed'],cfg['epochs']
    source = anchor(root,seed)
    require(folder.name==f'{arm}-{seed}' and arm==arch+mode==cfg['arm'] and cfg['initial_G']==sha256(source),
            'Wrong training identity')
    header,init = model(folder/'epoch-0.loupf',source,arch,True)
    _,terminal = model(folder/'final.loupf',source,arch,False)
    require(all(init[k][i]!=terminal[k][i] for k in init for i in range(2)),'Inactive live or EMA block')
    if arch=='R':
        require(sha256(folder/'epoch-0.loupf')==cfg['initial_G'],'V42 initial byte drift')
    text = (folder/'train.log').read_text()
    eligible = 1474560 if mode=='F' else 4137311
    banner = (f"[Parent] mode={MODES[mode]} anchor=1474560 parents=1474556 eligible={eligible} "
              f'excluded={4455399-eligible} period=24')
    require(all(token in text for token in (g.BALANCE, f'Loaded checkpoint {source} ',
        f'[Mode] resume training from --load-ckpt (explicit --epochs {epochs})',
        'Config: S=83 heads=2 s1_kind=3 reg=1 p_dim=14',f'params={WIDTH[arch]} | train=5000000 valid=1024 test=0',
        '[S1] Site joint=1','[S1] Angular transport=0','[S2] Bond joint=0','[S2] Scalar joint=0',
        '[SOAP] centered projected variance','[Loss] force_sites=12 force_huber_RMS_eV_A=0',
        f'[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates={epochs*g.train.UPDATES}',
        '[Checkpoint] Saved final.loupf [OK]')) and 'standardization_s=' not in text and
        re.findall(r'^\[S1\] ACE backbone=(\d+)$',text,re.M)==[str(int(arch=='B'))] and
        re.findall(r'^\[Parent\] .*$',text,re.M)==[banner],'Wrong architecture, parent or optimizer policy')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in valid]==[(h,'512') for h in HEADS]*(epochs+1) and
            all(0<=float(v)<math.inf for r in valid for v in r[1:4]),'Incomplete VALID')
    def heads(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in valid[2*i:2*i+2]}
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(epochs+1)],'Missing snapshots')
    expected = [r for r in sp.read_csv(root/'rotate_draw.csv') if r['mode']==mode and int(r['seed'])==seed
                and int(r['epoch'])<=epochs]
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for i,w,d,p,(ep,loss),r in zip(range(1,epochs+1),fields(text,'Work'),fields(text,'Draw'),
                                  fields(text,'ParentDraw'),losses,expected,strict=True):
        row = {k:int(w[k]) for k in g.train.WORK}
        require(i==int(ep)==row['epoch']==int(d['epoch'])==int(p['epoch'])==int(r['epoch']) and
                d['hash']==r['draw'] and p['parent']==r['parent_fnv'] and row['atoms']==int(r['atoms']) and
                row['s1_edges']==row['s2_edges']==int(r['edges']) and row['tail_edges']==0 and
                row['structures']==i*g.train.DRAW and row['updates']==i*g.train.UPDATES and
                (curve[-1]['train_s'] if curve else 0)<float(w['train_s'])<math.inf and 0<=float(loss)<math.inf,
                f'Wrong TRAIN exposure at {folder.name} epoch {i}')
        row.update(**{k:r[k] for k in ('draw','uid_fnv','parent_fnv','low_fnv','slot_fnv')},
                   loss=float(loss),train_s=float(w['train_s']),valid=heads(i))
        curve.append(row)
    return dict(init=init,terminal=terminal,header=header,initial_valid=heads(0),curve=curve)


def paired(a,b):
    """R and B with the same sampler: exact frames, order, atoms and both graphs."""
    require(a['header']==b['header'] and a['init']['prefix']==b['init']['prefix'],'Changed shared state')
    for x,y in zip(a['curve'],b['curve'],strict=True):
        require(all(x[k]==y[k] for k in (*g.train.WORK,'draw','uid_fnv','parent_fnv','slot_fnv','low_fnv')),
                'Architecture arms differ in TRAIN work')


def plan(root,old,info,p,host,arm):
    seed,_ = STATIONS[host]
    source = old['fits'][f'G-{seed}']
    sm = source['plan']['sm']
    require(source['plan']['host']==host and arm in pre.order(host,p['backbone']),'Host or order mismatch')
    return dict(md=info['pin'],source=info['archive'],seed=seed,host=host,sm=sm,gpu=source['plan']['gpu'],arm=arm,
        architecture=arm[0],mode=arm[1],binaries=info['builds'][str(sm)]['binaries'],initial_G=source['initial'],
        prepared=sha256(root/'prepared.json'),**{k:p[k] for k in ('epochs','runner','preflight','frozen','curation',
                                                                'release','boundary','proof','build')})


def stamps(root,manifest):
    # Retain hashes as primary identities. A change to a previously hashed
    # object or its symlink aborts this process rather than authorizing new bytes.
    paths = [root.parent/sp.RELEASE/k for k in manifest['files']]
    paths.extend(root.parent/path for path in sp.BASE['validation'])
    result = {}
    for path in paths:
        stat = path.stat()
        result[str(path)]=[str(path.resolve()),stat.st_dev,stat.st_ino,stat.st_size,stat.st_ctime_ns,stat.st_mtime_ns]
    return result


def validate_record(folder,arm,old,p,seed):
    record = metrics(folder,arm)
    baseline = old['fits'][f'G-{seed}']['initial_valid']
    require(all(abs(record['initial_valid'][h][k]-baseline[h][k])<=(.0011 if k=='S' else .0101)
                for h in HEADS for k in 'EFS'),'Initial VALID disagreement')
    if p['epochs']==72:
        prior = g.checked(folder.parents[2]/'loup-f3r-rotate-e24/results/rotate_e24.json',p['prior'])
        require(prior['fits'][folder.name]['initial']==sha256(folder/'epoch-0.loupf'),'Different E24 initialization')
    return record


def fit(root,old,manifest,info,p):
    host = platform.node().split('.')[0]
    seed,_ = STATIONS[host]
    stamp = stamps(root,manifest)
    sp.verify_data(root,manifest)
    for arm in pre.order(host,p['backbone']):
        folder = root/'runs'/f'{arm}-{seed}'
        cmd = p['commands'][folder.name]
        spec = plan(root,old,info,p,host,arm)
        require(sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'] and sha256(anchor(root,seed))==spec['initial_G']
                and stamp==stamps(root,manifest),'Changed native trainer, G anchor or ordered inputs')
        memory = scale.hardware(spec,p['capacity'])
        folder.mkdir()
        save(folder/'plan.json',spec)
        save(folder/'command.json',cmd)
        print('LAUNCH',folder,flush=True)
        start = time.perf_counter()
        with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
            subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                           cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-start
        require(stamp==stamps(root,manifest),'Inputs changed during fit')
        record = validate_record(folder,arm,old,p,seed)
        files = digests(folder)
        require(all(f'epoch-{i}.loupf' in files for i in range(p['epochs']+1)) and
                files[f"epoch-{p['epochs']}.loupf"]==files['final.loupf'],'Missing epoch or terminal mismatch')
        memory['peak_kib'] = int((folder/'peak_kib').read_text())
        save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory,inputs=stamp))
        (folder/'fit.tmp').replace(folder/'fit.json')
        print('READY',folder/'final.loupf',files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def report(root,old,manifest,info,p):
    sp.verify_data(root,manifest)
    rows,fits,budgets,common = [],{},{},{}
    for host,(seed,_) in STATIONS.items():
        records = {}
        identities = None
        for arm in pre.order(host,p['backbone']):
            name = f'{arm}-{seed}'
            folder = root/'runs'/name
            spec,cmd,receipt = [sp.load(folder/f'{x}.json') for x in ('plan','command','fit')]
            files = receipt['files']
            if identities is None:
                identities = receipt['inputs']
            require(identities==receipt['inputs'] and spec==plan(root,old,info,p,host,arm) and
                    cmd==p['commands'][name] and files[f"epoch-{p['epochs']}.loupf"]==files['final.loupf']==receipt['final'] and
                    all(files[k]==sha256(folder/k) for k in files),'Changed training evidence')
            record = validate_record(folder,arm,old,p,seed)
            records[arm] = record
            mem = receipt['memory']
            require(receipt['wall_s']>=record['curve'][-1]['train_s'] and
                    int((folder/'peak_kib').read_text())==mem['peak_kib']>0 and
                    mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                    mem['gpu_free_mib']>=14336 and mem['util_pct']<5,'Unverified memory or timing')
            fits[name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
                log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,
                **{k:v for k,v in record.items() if k!='curve'})
            for row in record['curve']:
                rows.append(dict(arm=arm,architecture=arm[0],mode=arm[1],seed=seed,host=host,
                    **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                    checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
        for arch in {a[0] for a in records}:
            f,t = records[arch+'F'],records[arch+'T']
            require(f['init']==t['init'] and f['header']==t['header'],'Different matched initialization')
            for x,y in zip(f['curve'],t['curve'],strict=True):
                require(all(x[k]==y[k] for k in ('epoch','updates','structures','atoms','parent_fnv','slot_fnv','low_fnv')),
                        'Mismatched parent slots')
        if p['epochs']==24:
            for mode in MODES:
                paired(records['R'+mode],records['B'+mode])
        curves = {k:v['curve'] for k,v in records.items()}
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        common[seed] = scale.matched(curves,budgets[seed])
        print('BUDGET',seed,budgets[seed],common[seed],flush=True)
    out = root/'results'
    out.mkdir()
    table = out/f"rotate_e{p['epochs']}.csv"
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(table.with_suffix('.json'),dict(scope='Parent rotation, terminal EMA. Internal VALID only.',root=str(root),
        build=info,prepared=sha256(root/'prepared.json'),table_sha256=sha256(table),fits=fits,matched_time=common,
        budget_s=budgets,**{k:p[k] for k in ('epochs','backbone','prior','control','release','boundary','proof',
                                             'draw','uptake','hist','curation')}))
    print('SIGNED',sha256(table.with_suffix('.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation',required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('root',type=Path)
    prep.add_argument('audit_sha256')
    prep.add_argument('native_pin')
    prep.add_argument('backbone',choices=['both','B','R'])
    prep.add_argument('--prior',help='Approved E24 report digest for H72 only')
    for op in ('fit','report'):
        parser = sub.add_parser(op)
        parser.add_argument('root',type=Path)
        parser.add_argument('prepared_sha256')
    args = cli.parse_args()
    root = args.root.resolve()
    if args.operation=='prepare':
        pre.prepare(root,args.audit_sha256,args.native_pin,args.backbone,args.prior)
    else:
        (fit if args.operation=='fit' else report)(root,*pre.approved(root,args.prepared_sha256))


if __name__=='__main__':
    main()
