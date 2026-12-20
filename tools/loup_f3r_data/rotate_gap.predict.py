#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Score private fixed probes only after authorization; reconcile signed terminal DEV separately."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import numpy as np

import scale_gap as old
import rotate_gap as panel
from rotate_gap import HOME, digest, pinned, require, records, save, load

TRAIN = '338a8e9f86fd7a9e0bd05e787eed199bec98515ab8ba5e5279ca087fa871738c'
E24 = '1fb339551643c7ed2e8515a134d209023dc6f62a4329414023378f82a4bfed94'
BUILD = '5c003f367ac374d46299fe17926f156129491eb7af6b1f3a44267dff81276f0a'
AUDIT = 'c9cb18d9e7092918bcd02e61b12bb973bd17ed2988307c2e79558701926228cf'
PANELS = {'matched':old.PROBE/'pool.xyz','families':Path('families.xyz')}


def study(args,dose):
    n = args.epochs
    root = HOME/f'loup-f3r-rotate-e{n}'
    run = load(root/f'results/rotate_e{n}.json',args.training)
    prep = load(root/'prepared.json',run['prepared'])
    require(prep['build']==BUILD and prep['boundary']==AUDIT,'unapproved engine or independent audit')
    if n==24:
        require(run['prepared']==E24,'different E24 schedule')
    else:
        prior = load(HOME/'loup-f3r-rotate-e24/results/rotate_e24.json',prep['prior'])
        require(prior['prepared']==E24,'different E24 baseline')
    build = load(root/'build.json',BUILD)
    audit = load(HOME/'loup-f3r-rotate-audit-v1/audit.json',AUDIT)
    require(run['build']==build and run['epochs']==prep['epochs']==n and prep['release']==panel.M5 and
            run['proof']==prep['proof']==audit['preflight_sha256']==dose['proof'] and
            prep['draw']==dose['draw'] and prep['control']==old.CONTROL,'different rotation proof or build')
    require(prep['backbone'] in (('both',) if n==24 else ('R','B')),'unexpected backbone')
    arms = [b+m for b in ('RB' if n==24 else prep['backbone']) for m in 'FT']
    driver,models = terminals(root,arms,prep,run,root/f'results/rotate_e{n}.csv')
    return driver,arms,models,run


def terminals(root,arms,prep,run,csv):
    n = run['epochs']
    table = records(pinned(root/'rotate_draw.csv',prep['draw']))
    draws = {(r['mode'],int(r['seed']),int(r['epoch'])):r for r in table}
    summary = records(pinned(csv,run['table_sha256']))
    expected = {(a,s,e) for a in arms for s in old.SEEDS for e in range(1,n+1)}
    require(len(summary)==len(expected) and
            {(r['arm'],int(r['seed']),int(r['epoch'])) for r in summary}==expected,'incomplete comparison table')
    modes = {arm:('T' if arm=='MED' else arm[1]) for arm in arms}
    for r in summary:
        ref = draws[modes[r['arm']],int(r['seed']),int(r['epoch'])]
        require(all(r[k]==ref[k] for k in ('draw','uid_fnv','parent_fnv','slot_fnv','low_fnv','atoms')) and
                int(r['updates'])==4096*int(r['epoch']) and int(r['structures'])==256*int(r['updates']),
                'different signed native stream')
    # The supplementary FT dispatch must use the exact signed DEV executable.
    sm = '86' if arms==('FT',) else '89'
    driver = root/f'src{sm}/tools/loup_f_gate1/bin/loup_f_forces'
    pinned(driver,run['build']['builds'][sm]['binaries']['loup_f_forces'])
    models = {}
    for arm in arms:
        for seed in old.SEEDS:
            name = f'{arm}-{seed}'
            signed = run['fits'][name]
            folder = root/'runs'/name
            receipt = load(folder/'fit.json',signed['fit_sha256'])
            files = receipt['files']
            model = folder/'final.loupf'
            require(files['final.loupf']==files[f'epoch-{n}.loupf']==receipt['final']==signed['final'] and
                    files['train.log']==signed['log_sha256'] and files['epoch-0.loupf']==signed['initial'],
                    'not signed terminal EMA')
            for k in ('train.log','final.loupf',f'epoch-{n}.loupf','command.json','plan.json'):
                pinned(folder/k,files[k])
            require(json.loads((folder/'command.json').read_text())==signed['command']==prep['commands'][name] and
                    json.loads((folder/'plan.json').read_text())==signed['plan'] and
                    signed['plan']['prepared']==run['prepared'],'different command or plan')
            log = (folder/'train.log').read_text()
            mode = 'base' if modes[arm]=='F' else 'rotate'
            version = {'RF':42,'RT':42,'BF':44,'BT':44,'MT':46,'MED':47,'FT':48}[arm]
            marker = {46:'[S1] MIRAP-S=1',47:'[S1] MIRAP-M=1',
                      48:'[S1] FACTO-S=1'}.get(version,f'[S1] ACE backbone={int(version==44)}')
            with model.open('rb') as f:
                require(f.read(12)==f'LOUPFV{version}'.encode()+version.to_bytes(4,'little'),'checkpoint version')
            require(marker in log and f'[Parent] mode={mode} anchor=1474560 ' in log,
                    'architecture or sampler not engaged')
            for marker,key in [('Draw','draw'),('ParentDraw','parent_fnv')]:
                field = 'hash' if marker=='Draw' else 'parent'
                found = re.findall(rf'^\[{marker}\] epoch=(\d+) {field}=([0-9a-f]{{16}})$',log,re.M)
                require(found==[(str(i),draws[modes[arm],seed,i][key]) for i in range(1,n+1)],'native slot mismatch')
            models[name] = model
    require(set(run['fits'])==set(models),'missing comparison cells')
    return driver,models


def predict(args,driver,models,*,panels=PANELS):
    dest = Path(f'predictions{args.epochs}')
    dest.mkdir(exist_ok=True)
    pinned(old.GUARD,'4a0dd66cf3efb9ea40f134ca72a54ba8c2739a70735104759d01bd8c50df91e2')
    cmd = ['python3','-B',old.GUARD]
    facto = getattr(args,'facto',False)
    if facto:
        src = HOME/'loup-f3r-facto-e24/src86'
        require(socket.gethostname()=='trillian','different FT host')
        require(driver==src/'tools/loup_f_gate1/bin/loup_f_forces','different FT prediction driver')
        loader = pinned(src.parent/'tools/loup_f3r_screen/facto_loader.py',
                        '22a842eb910a30fc2b06a0144e1054164e1e26932c8d16b07c57d2e42cc86241')
        verify = [sys.executable,'-B',loader,'86',src]
        subprocess.run(verify,check=True)
        cmd.extend([*verify,'--'])
    cmd.extend(['bash','-eC','-c',
                'while (( $# )); do "$1" "$2" omat24 "$3" >"$4" 2>"$5"; shift 5; done','terminal'])
    outputs = {}
    for name,model in models.items():
        for label,xyz in panels.items():
            file = dest/f'{name}.{label}.csv'
            require(not file.exists() and not file.with_suffix('.stderr').exists(),'existing output')
            cmd.extend((driver,model,xyz,file,file.with_suffix('.stderr')))
            outputs[file.name] = file
    for i in range(3):
        if i:
            time.sleep(1)
        old.idle(capability='8.6' if facto else '8.9')
    rc = subprocess.run(cmd).returncode
    if rc:
        sys.exit(rc)
    save(dest/'predictions.json',dict(host=socket.gethostname(),training=args.training,dose=args.dose,
         driver=digest(driver),script=digest(Path(__file__)),files={k:digest(f) for k,f in outputs.items()}))


def check_dev(path,dev,model,name,n,ref,original,pred,*,core=2,marker=None):
    rec = dev['points'][name][str(n)]
    folder = path/name/str(n)
    point = load(folder/'inference.json',rec['receipt'])
    require(point['model']==rec['model']==model and point['epoch']==n,'different DEV model')
    log = pinned(folder/'efs.log',point['files']['efs.log']).read_text()
    if marker is None:
        marker = f"[S1] ACE backbone={int(name[0]=='B')}"
    require(marker in log,'DEV architecture mismatch')
    source = pinned(folder/'omat24.csv',point['files']['omat24.csv'])
    with source.open() as f:
        require(next(f).strip()==f'# zbl={core}' and next(f).strip()==old.report.be.cf.COLUMNS,'DEV header')
        def general():
            for line in f:
                if int(line.partition(',')[0])>=2048:
                    break
                yield line
        data = np.loadtxt(general(),delimiter=',')
    rmse = 1000*np.sqrt(np.mean((data[:,6:]-data[:,3:6])**2))
    require(abs(rmse-rec['masks']['general']['rmse'])<1e-8,'DEV metric mismatch')
    match = data[~np.isin(data[:,0],[783,1873])]
    use = ref.frame%2==0
    idx = np.arange(len(original))-np.repeat(np.cumsum(ref.length[::2])-ref.length[::2],ref.length[::2])
    require(np.array_equal(match[:,0],original) and np.array_equal(match[:,1],idx) and
            np.array_equal(match[:,2],ref.z[use]) and np.allclose(match[:,3:6],ref.ref[use],rtol=0,atol=1e-12),
            'different DEV identities, order or labels')
    diff = pred[use]-match[:,6:]
    maximum,rms = float(np.max(np.abs(diff))),float(np.sqrt(np.mean(diff**2)))
    require(maximum<1e-4 and rms<1e-6,f'{name} DEV parity failed: {maximum}, {rms}')
    return dict(inference=rec['receipt'],general=rmse,max_abs_eVA=maximum,rms_eVA=rms)


def verify(args,dose,driver,arms,models,run):
    n = args.epochs
    path = HOME/f'loup-f3r-mature/development/rotate-e{n}'
    dev = load(path/f'rotate_development_e{n}.json',args.development)
    require(dev['training']['training_report']==args.training and dev['engine']==run['build']['pin'] and
            dev['source']==run['build']['archive'],'different DEV release')
    pred = Path(f'predictions{n}')
    proof = load(pred/'predictions.json',args.predictions)
    require(proof['training']==args.training and proof['driver']==digest(driver) and proof['dose']==args.dose,
            'different prediction inputs')
    pairs = old.probe()
    rows = {'matched':pairs,'families':panel.family_rows(dose['freeze'])}
    sse = np.empty((len(arms),3,sum(map(len,rows.values()))))
    parity = {}
    offset = 0
    for label,xyz in PANELS.items():
        ref = old.report.pilot_panel(old.report.labels(xyz))
        require(np.array_equal(ref.length,[int(r['sites']) for r in rows[label]]),'site mismatch')
        if label=='matched':
            original = np.repeat([int(r['index']) for r in pairs[::2]],ref.length[::2])
        for i,(name,model) in enumerate(models.items()):
            file = pred/f'{name}.{label}.csv'
            with pinned(file,proof['files'][file.name]).open() as f:
                require(next(f).strip()=='# zbl=2','changed core correction')
            forces = old.report.paired.load(file,ref)
            if label=='matched':
                parity[name] = check_dev(path,dev,run['fits'][name]['final'],name,n,ref,original,forces)
            diff = forces-ref.ref
            sse[i//3,i%3,offset:offset+len(ref.length)] = np.bincount(ref.frame,np.sum(diff**2,axis=1))
        offset += len(ref.length)
    out = Path(f'errors{n}.npy')
    with out.open('xb') as f:
        np.save(f,sse,allow_pickle=False)
    print('Maximum DEV difference',max(v['max_abs_eVA'] for v in parity.values()))
    save(Path(f'errors{n}.json'),dict(training=args.training,development=args.development,predictions=args.predictions,
         e24=dev['training']['e24'],diagnostic=dev['screen']['diagnostic'] if n==24 else None,
         arms=arms,seeds=old.SEEDS,driver=digest(driver),checks=parity,script=digest(Path(__file__)),
         dose=args.dose,sse=digest(out),pool=old.POOL,families=TRAIN))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('predict','verify'))
    cli.add_argument('epochs',type=int,choices=(24,72))
    cli.add_argument('training')
    cli.add_argument('dose')
    cli.add_argument('--development')
    cli.add_argument('--predictions')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()),'private workspace')
    dose = load(Path('dose.json'),args.dose)
    train = load(Path('families.json'),TRAIN)
    require(dose['freeze']==train['freeze'] and old.POOL==dose['pool'] and old.PAIRS==dose['pairs'],
            'different probe')
    pinned(PANELS['families'],train['xyz'])
    pinned(PANELS['matched'],old.POOL)
    driver,arms,models,run = study(args,dose)
    if args.stage=='predict':
        require(not args.development and not args.predictions,'prediction uses training handoff only')
        predict(args,driver,models)
    else:
        require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and args.development and args.predictions,
                'CPU only; signed DEV and prediction receipts required')
        verify(args,dose,driver,arms,models,run)


if __name__=='__main__':
    main()
