#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One fixed X3 substitution companion to M3, never part of the primary study."""

import argparse
import math
from pathlib import Path
import platform
import re
import subprocess
import time

import scale
import x3_preflight as xp
from x3_preflight import STATIONS, g, read_csv, require, save, sha256, sp


def metrics(folder,arm):
    root = folder.parents[1]
    seed = int(folder.name.rsplit('-',1)[1])
    require(arm=='X3' and folder.name==f'X3-{seed}','Wrong X3 folder')
    source = root.parent/sp.G_ARCHIVE/'runs'/f'G-{seed}'/'epoch-0.loupf'
    text = (folder/'train.log').read_text()
    require(all(t in text for t in (g.BALANCE, f'Loaded checkpoint {source} (722731 params, S=83 heads=2',
        '[Mode] resume training from --load-ckpt (explicit --epochs 24)',
        'Config: S=83 heads=2 s1_kind=3 reg=1 p_dim=14','params=722731 | train=3000000 valid=1024 test=0',
        '[S1] Site joint=1','[S1] Angular transport=0','[S2] Bond joint=0','[S2] Scalar joint=0',
        '[SOAP] centered projected variance','[Loss] force_sites=12 force_huber_RMS_eV_A=0',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Checkpoint] Saved final.loupf [OK]')) and 'standardization_s=' not in text,'Wrong X3 configuration')
    begin,end = folder/'epoch-0.loupf',folder/'final.loupf'
    header = g.header(begin)
    require(sha256(source)==sha256(begin) and header==g.header(end),'Changed G anchor or statistics')
    init,terminal = (g.train.payload(path,True) for path in (begin,end))
    require(all(init[k][i]!=terminal[k][i] for k in ('shared','extra') for i in range(2)),'Inactive X3 V42')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[4]) for r in valid]==[(h,'512') for h in sp.HEADS]*25 and
            all(0<=float(v)<math.inf for r in valid for v in r[1:4]),'Incomplete VALID')
    def heads(i):
        return {r[0]:dict(zip('EFS',map(float,r[1:4]))) for r in valid[2*i:2*i+2]}
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in scale.fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)],'Wrong save interval')
    expected = [r for r in read_csv(root/'scale_draw.csv') if r['arm']==arm and int(r['seed'])==seed]
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for i,w,d,(ep,loss),r in zip(range(1,25),scale.fields(text,'Work'),scale.fields(text,'Draw'),losses,expected,strict=True):
        row = {k:int(w[k]) for k in g.train.WORK}
        require(i==int(ep)==row['epoch']==int(d['epoch'])==int(r['epoch']) and d['hash']==r['draw'] and
                row['atoms']==int(r['atoms']) and row['s1_edges']==row['s2_edges']==int(r['edges']) and
                row['structures']==i*g.train.DRAW and row['updates']==i*g.train.UPDATES and row['tail_edges']==0 and
                (curve[-1]['train_s'] if curve else 0)<float(w['train_s'])<math.inf and 0<=float(loss)<math.inf,
                f'Wrong TRAIN exposure at {folder.name} epoch {i}')
        row.update(draw=r['draw'],uid_fnv=r['uid_fnv'],loss=float(loss),train_s=float(w['train_s']),valid=heads(i))
        curve.append(row)
    return dict(init=init,terminal=terminal,header=header,initial_valid=heads(0),curve=curve)


def plan(root,old,prep,host):
    seed,_ = STATIONS[host]
    p = old['fits'][f'G-{seed}']['plan']
    require(p['host']==host,'Wrong host')
    return dict(p,arm='X3',prepared=sha256(root/'prepared.json'),
                **{k:prep[k] for k in ('runner','release','boundary','curation','frozen','preflight','primary')})


def fit(root,old,prep,manifest):
    host = platform.node().split('.')[0]
    seed,order = STATIONS[host]
    for arm in order:
        require((root.parent/xp.SCALE/'runs'/f'{arm}-{seed}'/'fit.json').is_file(),'Primary device pair not finished')
    control = scale.controls(root,old,seed)
    xp.verify_data(root,manifest)
    folder = root/'runs'/f'X3-{seed}'
    cmd = prep['commands'][folder.name]
    p = plan(root,old,prep,host)
    require(sha256(Path(cmd[0]))==p['binaries']['loup_f_train'] and
            sha256(Path(cmd[cmd.index('--load-ckpt')+1]))==old['fits'][f'G-{seed}']['initial'],
            'Changed trainer or initialization')
    memory = scale.hardware(p,prep['capacity']['X3'])
    folder.mkdir()
    save(folder/'plan.json',p)
    save(folder/'command.json',cmd)
    print('LAUNCH',folder,flush=True)
    start = time.perf_counter()
    with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
        subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                       cwd=folder,stdout=out,stderr=err,check=True)
    wall = time.perf_counter()-start
    record = metrics(folder,'X3')
    scale.paired(control,record)
    files = scale.digests(folder)
    require(all(f'epoch-{i}.loupf' in files for i in range(25)) and
            files['epoch-24.loupf']==files['final.loupf'],'Missing epoch or terminal mismatch')
    memory['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.tmp',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory))
    (folder/'fit.tmp').replace(folder/'fit.json')
    print('READY',folder/'final.loupf',files['final.loupf'],wall,memory['peak_kib'],flush=True)


def report(root,old,prep,manifest,primary_sha):
    xp.verify_data(root,manifest)
    primary = root.parent/xp.SCALE
    base = g.checked(primary/'results/scale_e24.json',primary_sha)
    require(base['prepared']==xp.PRIMARY and base['control']==sp.CONTROL and
            sha256(primary/'results/scale_e24.csv')==base['table_sha256'],'Wrong primary report')
    rows,fits,budgets,common = [],{},{},{}
    for host,(seed,_) in STATIONS.items():
        control = scale.controls(root,old,seed)
        curves = {}
        for arm,source in (('G',root.parent/sp.G_ARCHIVE),('M3',primary),('X3',root)):
            name = f'{arm}-{seed}'
            folder = source/'runs'/name
            p,cmd,receipt = [sp.load(folder/f'{x}.json') for x in ('plan','command','fit')]
            files = receipt['files']
            signature = sha256(folder/'fit.json')
            if arm!='X3':
                signed = base['fits'][name]
                require(signed['fit_sha256']==signature and signed['plan']==p and signed['command']==cmd and
                        signed['final']==sha256(folder/'final.loupf'),'Changed control')
                fits[name] = signed
                record = control if arm=='G' else scale.metrics(folder,'M3')
            else:
                require(p==plan(root,old,prep,host) and prep['commands'][name]==cmd and
                        files['epoch-24.loupf']==files['final.loupf']==receipt['final'] and
                        files['epoch-0.loupf']==fits[f'G-{seed}']['initial'] and
                        all(files[k]==sha256(folder/k) for k in files),'Changed X3 fit')
                record = metrics(folder,arm)
                scale.paired(control,record)
                for x,m in zip(record['curve'],curves['M3'],strict=True):
                    require(x['draw']==m['draw'] and x['uid_fnv']!=m['uid_fnv'],'Wrong M3 ordinal coupling')
                mem = receipt['memory']
                require(receipt['wall_s']>=record['curve'][-1]['train_s'] and
                        int((folder/'peak_kib').read_text())==mem['peak_kib']>0 and
                        mem['host_available_bytes']>=prep['capacity']['X3']['min_available_gib']*sp.GIB and
                        mem['gpu_free_mib']>=14336 and mem['util_pct']<5,'Resource or timing gate failed')
                fits[name] = dict(plan=p,command=cmd,fit_sha256=signature,wall_s=receipt['wall_s'],
                    log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,
                    **{k:v for k,v in record.items() if k!='curve'})
            curves[arm] = record['curve']
            for row in curves[arm]:
                rows.append(dict(arm=arm,seed=seed,host=host,**{k:v for k,v in row.items() if k!='valid'},
                                 **g.flattened(row['valid']),checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        common[seed] = scale.matched(curves,budgets[seed])
        print('BUDGET',seed,budgets[seed],common[seed],flush=True)
    out = root/'results'
    out.mkdir()
    table = out/'x3_e24.csv'
    xp.write(table,rows)
    save(table.with_suffix('.json'),dict(scope='X3 vs M3 and G: fixed steps. Internal VALID only.',root=str(root),
        build=old['build'],prepared=sha256(root/'prepared.json'),control=sp.CONTROL,primary=primary_sha,
        release=prep['release'],boundary=prep['boundary'],draw=prep['draw'],uptake=prep['uptake'],witness=prep['witness'],
        table_sha256=sha256(table),fits=fits,matched_time=common,budget_s=budgets))
    print('SIGNED',sha256(table.with_suffix('.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','fit','report'])
    cli.add_argument('root',type=Path)
    cli.add_argument('sha256',help='Approved X3 audit digest for prepare; X3 prepared digest otherwise')
    cli.add_argument('--primary',help='Verified scale_e24.json digest (report only)')
    args = cli.parse_args()
    root = args.root.resolve()
    require(root.name=='loup-f3r-x3-e24' and (args.action=='report')==bool(args.primary),'Wrong study or primary')
    old = sp.control(root)
    if args.action=='prepare':
        xp.prepare(root,old,args.sha256)
        return
    prep,manifest = xp.approved(root,old,args.sha256)
    if args.action=='fit':
        fit(root,old,prep,manifest)
    else:
        report(root,old,prep,manifest,args.primary)


if __name__=='__main__':
    main()
