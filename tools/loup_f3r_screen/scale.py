#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Same-parent static OMat scale: two V42 fits per guarded host; reuse signed G."""

import argparse
import csv
import math
from pathlib import Path
import platform
import re
import subprocess
import time

import scale_preflight as pre
from scale_preflight import STATIONS, g, load, read_csv, require, save, sha256
from screen import HEADS, digests, fields


def controls(root,old,seed):
    name = f'G-{seed}'
    folder = root.parent/pre.G_ARCHIVE/'runs'/name
    record = g.metrics(folder,'G')
    signed = old['fits'][name]
    require(all(record[k]==signed[k] for k in ('init','terminal','initial_valid','header')),
            'G replay disagrees with signed model')
    return record


def metrics(folder,arm):
    seed = int(folder.name.rsplit('-',1)[1])
    require(arm in ('M3','M5') and folder.name==f'{arm}-{seed}','Wrong scale arm')
    root = folder.parents[1]
    source = root.parent/pre.G_ARCHIVE/'runs'/f'G-{seed}'/'epoch-0.loupf'
    text = (folder/'train.log').read_text()
    require(all(marker in text for marker in ('[Mode] resume training from --load-ckpt (explicit --epochs 24)',
        g.BALANCE, f'Loaded checkpoint {source} (722731 params, S=83 heads=2',
        '[SOAP] centered projected variance','[Loss] force_sites=12 force_huber_RMS_eV_A=0',
        'Config: S=83 heads=2 s1_kind=3 reg=1 p_dim=14',f'params=722731 | train={pre.SIZE[arm]} valid=1024 test=0',
        '[S1] Site joint=1','[S1] Angular transport=0','[S2] Bond joint=0','[S2] Scalar joint=0',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Checkpoint] Saved final.loupf [OK]')) and 'standardization_s=' not in text,
        'Incomplete or wrong native scale run')
    begin,end = folder/'epoch-0.loupf', folder/'final.loupf'
    require(sha256(source)==sha256(begin),'Not byte-identical to G epoch zero')
    header = g.header(begin)
    require(header==g.header(end),'Changed vocabulary, E0 or standardization')
    init,terminal = (g.train.payload(path,True) for path in (begin,end))
    require(all(init[k][i]!=terminal[k][i] for k in ('shared','extra') for i in range(2)), 'Inactive V42')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in valid]==[(h,'512') for h in HEADS]*25 and
            all(0<=float(v)<math.inf for r in valid for v in r[1:4]),'Incomplete or invalid E/F/S')
    def heads(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in valid[2*i:2*i+2]}
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)],'Wrong checkpoint schedule')
    expected = [r for r in read_csv(root/'scale_draw.csv') if r['arm']==arm and int(r['seed'])==seed]
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for i,w,d,(ep,loss),r in zip(range(1,25),fields(text,'Work'),fields(text,'Draw'),losses,expected,strict=True):
        row = {k:int(w[k]) for k in g.train.WORK}
        require(i==int(ep)==row['epoch']==int(d['epoch'])==int(r['epoch']) and d['hash']==r['draw'] and
                row['atoms']==int(r['atoms']) and row['s1_edges']==row['s2_edges']==int(r['edges']) and
                row['structures']==i*g.train.DRAW and row['updates']==i*g.train.UPDATES and row['tail_edges']==0 and
                (curve[-1]['train_s'] if curve else 0)<float(w['train_s'])<math.inf and 0<=float(loss)<math.inf,
                f'Wrong TRAIN exposure at {folder.name} epoch {i}')
        row.update(draw=r['draw'],uid_fnv=r['uid_fnv'],loss=float(loss),train_s=float(w['train_s']),valid=heads(i))
        curve.append(row)
    return dict(init=init,terminal=terminal,header=header,initial_valid=heads(0),curve=curve)


def paired(control,record):
    """The schedule is paired, not the sampled frames or sequence of low replays."""
    require(control['header']==record['header'] and control['init']==record['init'],'Changed initialization')
    require(all(abs(control['initial_valid'][h][k]-record['initial_valid'][h][k])<=(.0011 if k=='S' else .0101)
                for h in HEADS for k in 'EFS'),'Initial VALID disagreement')
    for a,b in zip(control['curve'],record['curve'],strict=True):
        require(all(a[k]==b[k] for k in ('epoch','updates','structures')) and a['draw']!=b['draw']
                and a['uid_fnv']!=b['uid_fnv'],'Wrong scaling or exposure')


def plan(root,old,prep,host,arm):
    seed,order = STATIONS[host]
    p = old['fits'][f'G-{seed}']['plan']
    require(p['host']==host and arm in order,'Wrong arm/seed allocation')
    return dict(p,arm=arm,prepared=sha256(root/'prepared.json'),
                **{k:prep[k] for k in ('runner','release','boundary','curation','frozen','preflight')})


def free_memory():
    """Available physical memory and the tightest enclosing cgroup v2 limit; never count swap."""
    kib, = [int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')]
    available = kib*1024
    base = Path('/sys/fs/cgroup')
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            path = base/line[3:].lstrip('/')
            while path!=base:
                maximum = path/'memory.max'
                if maximum.exists() and (limit:=maximum.read_text().strip())!='max':
                    available = min(available,int(limit)-int((path/'memory.current').read_text()))
                path = path.parent
    return available


def hardware(p,limit):
    free = free_memory()
    gpu = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,compute_cap',
                                   '--format=csv,noheader'],text=True).strip()
    require(p['gpu']==gpu,'Not the signed G workstation GPU')
    available,util = map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu',
                                '--format=csv,noheader,nounits'],text=True).split(','))
    print('PREFLIGHT',p['host'],p['arm'],free,limit['min_available_gib'],available,util,flush=True)
    if free < limit['min_available_gib']*pre.GIB or available < 14336 or util>=5:
        raise SystemExit(75)
    return dict(host_available_bytes=free,gpu_free_mib=available,util_pct=util)


def fit(root,old,prep,manifest):
    host = platform.node().split('.')[0]
    seed,order = STATIONS[host]
    control = controls(root,old,seed)
    for arm in order:
        pre.verify_data(root,manifest,arm)
        folder = root/'runs'/f'{arm}-{seed}'
        cmd = prep['commands'][folder.name]
        p = plan(root,old,prep,host,arm)
        require(sha256(Path(cmd[0]))==p['binaries']['loup_f_train'] and
                sha256(Path(cmd[cmd.index('--load-ckpt')+1]))==old['fits'][f'G-{seed}']['initial'],
                'Changed native binary or G epoch zero')
        memory = hardware(p,prep['capacity'][arm])
        folder.mkdir()
        save(folder/'plan.json',p)
        save(folder/'command.json',cmd)
        print('LAUNCH',folder,flush=True)
        start = time.perf_counter()
        with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
            subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                           cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-start
        record = metrics(folder,arm)
        paired(control,record)
        files = digests(folder)
        require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
                files['epoch-24.loupf']==files['final.loupf'],'Missing epoch or terminal mismatch')
        memory['peak_kib'] = int((folder/'peak_kib').read_text())
        save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory))
        (folder/'fit.tmp').replace(folder/'fit.json')
        print('READY',folder/'final.loupf',files['final.loupf'],wall,memory['peak_kib'],flush=True)


def matched(curves,budget):
    return {arm:max(r['epoch'] for r in curve if r['train_s']<=budget) for arm,curve in curves.items()}


def report(root,old,prep,manifest):
    pre.verify_data(root,manifest)
    require(pre.verify_replay(root,root,pre.SIZE)==prep['sampling'],'Changed replay or uncertainty')
    rows,fits,budgets,common,within_g = [],{},{},{},{}
    for host,(seed,order) in STATIONS.items():
        control = controls(root,old,seed)
        curves = {'G':control['curve']}
        for arm in ('G',*order):
            name = f'{arm}-{seed}'
            if arm=='G':
                fits[name] = old['fits'][name]
                folder = root.parent/pre.G_ARCHIVE/'runs'/name
                files = load(folder/'fit.json')['files']
            else:
                folder = root/'runs'/name
                p,cmd,receipt = [load(folder/f'{x}.json') for x in ('plan','command','fit')]
                require(p==plan(root,old,prep,host,arm) and cmd==prep['commands'][name],'Wrong plan or recipe')
                files = receipt['files']
                names = {f'epoch-{i}.loupf' for i in range(25)}
                names.update(('final.loupf','plan.json','command.json','train.log','train.stderr','peak_kib'))
                require(set(files)==names and files['epoch-24.loupf']==files['final.loupf']==receipt['final'] and
                        files['epoch-0.loupf']==fits[f'G-{seed}']['initial'],'Changed fit artifacts')
                record = metrics(folder,arm)
                paired(control,record)
                curves[arm] = record['curve']
                memory = receipt['memory']
                require(receipt['wall_s']>=curves[arm][-1]['train_s'] and
                        int((folder/'peak_kib').read_text())==memory['peak_kib']>0 and
                        memory['host_available_bytes']>=prep['capacity'][arm]['min_available_gib']*pre.GIB and
                        memory['gpu_free_mib']>=14336 and memory['util_pct']<5,'Unverified resource or timing data')
                fits[name] = dict(plan=p,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
                    log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=memory,
                    **{k:v for k,v in record.items() if k!='curve'})
            require(all(files[k]==sha256(folder/k) for k in files),'Changed training evidence')
            for row in curves[arm]:
                rows.append(dict(arm=arm,seed=seed,host=host,**{k:v for k,v in row.items() if k!='valid'},
                                 **g.flattened(row['valid']),checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        common[seed] = matched(curves,budgets[seed])
        within_g[seed] = matched(curves,curves['G'][-1]['train_s'])
        print('BUDGET',seed,budgets[seed],common[seed],flush=True)
    out = root/'results'
    out.mkdir()
    table = out/'scale_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(table.with_suffix('.json'),dict(scope='Scale E24: matched updates; different draws. Internal VALID only.',
        root=str(root),build=old['build'],prepared=sha256(root/'prepared.json'),control=pre.CONTROL,
        release=prep['release'],boundary=prep['boundary'],draw=prep['draw'],uptake=prep['uptake'],order=STATIONS,
        table_sha256=sha256(table),fits=fits,matched_time=common,budget_s=budgets,g_budget=within_g))
    print('SIGNED',sha256(table.with_suffix('.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','fit','report'])
    cli.add_argument('root',type=Path)
    cli.add_argument('sha256',help='Approved audit.json digest for prepare; prepared.json digest otherwise')
    args = cli.parse_args()
    root = args.root.resolve()
    old = pre.control(root)
    if args.action=='prepare':
        pre.prepare(root,old,args.sha256)
        return
    prep,manifest = pre.approved(root,old,args.sha256)
    (fit if args.action=='fit' else report)(root,old,prep,manifest)


if __name__=='__main__':
    main()
