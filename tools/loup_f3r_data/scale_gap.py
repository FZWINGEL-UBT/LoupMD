#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fixed matched OMat24 terminal diagnostic. CPU prepare, signed GPU stages, CPU report.

Use a new private working directory directly below HOME. Put tools/loup_f3r_screen
on PYTHONPATH. No training, rematching, epoch selection or locked labels.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import numpy as np
import report

HOME = Path('/mnt/homes/zwingel')
G = HOME/'loup-f3r-curated-v1'
M = HOME/'loup-f3r-scale-v1'
X = HOME/'loup-f3r-x3-v1'
RUN = HOME/'loup-f3r-scale-e24'
OLD = HOME/'loup-f3r-curated-e24'
NEW = HOME/'loup-f3r-x3-e24'
PROBE = HOME/'loup-f3r-e24-gap/matched'
PAIRS = 'c6f2ec8e4ee4997b48e99665747b2ace272a9ed4d29843cd970a6b377e7f0860'
POOL = 'd000cf66a4b3f675879a90829f65b85b26cd5c3bb4126c894e942861ec666b39'
CONTROL = '235bcb6cf0127cc0e4f3f750b64352564b11fdae7517a49570d71d0ab444e199'
PREP = '161426b2af3afeef79daa7125f70ee8d2dbf9ed05a177f413dcf428d8349807b'
XPROOF = '3e54488732dbe2144fe22199a5069ccbb66bd5634c46843790061b9098885857'
GATE = RUN/'src89/tools/loup_f_gate1'
DRIVER = GATE/'bin/loup_f_forces'
GUARD = HOME/'loupmd-s140-20261119/gpu_guard.py'
SEEDS = (42,43,44)
ARMS = ('G','M3','M5','X3')
ORDINARY = 1474560
SIZES = dict(G=ORDINARY, M3=ORDINARY+980839, M5=ORDINARY+2980839, X3=ORDINARY+980839)
N = 2046


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def pin(path, digest):
    require(report.sha256(path)==digest, path)
    return path


def load(path, digest):
    return json.loads(pin(path,digest).read_text())


def save(path, data):
    with path.open('x') as out:
        json.dump(data,out,sort_keys=True,allow_nan=False,indent=2)
        out.write('\n')
    print(path,report.sha256(path),flush=True)


def probe():
    rows = report.rows(pin(PROBE/'pairs.csv',PAIRS))
    pin(PROBE/'pool.xyz',POOL)
    require(len(rows)==N*2 and [r['group'] for r in rows]==['dev','train']*N,'changed panel')
    return rows


def frame(f):
    line = next(f)
    return line + b''.join(next(f) for _ in range(int(line)+1))


def check_frame(block, row):
    require(hashlib.sha256(block).hexdigest()==row['frame_sha256'] and
            ('sid='+row['uid']).encode() in block.split(b'\n',2)[1].split() and
            int(block.split(b'\n',1)[0])==int(row['sites']),'identity/label mismatch')


def boundary(rows, prepared):
    proof = load(HOME/'loup-f3r-scale-audit-v1/audit.json',prepared['boundary'])
    x = load(HOME/'loup-f3r-x3-audit-v1/audit.json',XPROOF)
    require(x['primary_audit_sha256']==prepared['boundary'] and
            x['boundary_sha256']==proof['boundary_sha256'] and
            x['G_sha256']==proof['G_sha256']==prepared['curation'] and
            x['primary_manifest_sha256']==proof['manifest_sha256']==prepared['release'],'changed lineage')
    folder = HOME/'loup-f3r-scale-boundary-v1'
    b = load(folder/'boundary.json',proof['boundary_sha256'])
    source = str((PROBE/'pairs.csv').relative_to(HOME))
    require(b['inputs'][source]==PAIRS and b['rows'][source]==2*N,'probe not included in denial')
    hard = load(folder/'hard.json',b['hard_sha256'])
    for key,col in [('uids','uid'),('parents','parent'),('forms','reduced_formula')]:
        require({r[col] for r in rows}.issubset(hard[key]),'missing probe exclusion: '+col)
    base = load(M/'manifest.json',prepared['release'])
    variant = load(X/'manifest.json',x['manifest_sha256'])
    ordinary = base['files']['ordinary.xyz']
    require(ordinary['frames']==ORDINARY and ordinary['sha256']==variant['files']['ordinary.xyz']['sha256'] and
            variant['omat_order'][0]=='ordinary.xyz' and (X/'ordinary.xyz').samefile(M/'ordinary.xyz'),
            'unverified X3 prefix')
    pin(M/'ordinary.xyz',ordinary['sha256'])
    return ordinary


def joined(rows, prepared):
    ordinary = boundary(rows,prepared)
    c = load(G/'curation.json',prepared['curation'])
    require(c['draw']==dict(base=315276,eligible=132598,epoch_samples=1048576,other=438439,
                            protected=229325,replay=65536),'changed eligibility or quotas')
    dev,train = ({int(r['index']):r for r in part} for part in (rows[::2],rows[1::2]))
    require(set(dev)==set(range(2048))-{783,1873} and len(train)==N and 0<=min(train)<=max(train)<720896,
            'original indices')
    for part in (dev,train):
        require(sum(int(r['sites']) for r in part.values())==27721 and
                all(len({r[k] for r in part.values()})==N for k in ('uid','parent','reduced_formula')),
                'changed matching population')
    with (PROBE/'pool.xyz').open('rb') as f:
        for r in rows:
            check_frame(frame(f),r)
        require(not f.read(1),'extra frame')
    development = pin(HOME/'loup-f-long120/panel/omat24.xyz',
                      '5690975efd01c58038a437991269d22a8775be46dbe521e1e342fbd6d7291ba8')
    with development.open('rb') as f:
        for i in range(2048):
            block = frame(f)
            if i in dev:
                check_frame(block,dev[i])
    # The scale inputs consist of this exact ordered G prefix, additions and the protected tail.
    # Compare complete bytes, not just UIDs, and extract every probe at its original ordinal.
    with (G/'G/omat24.xyz').open('rb') as f:
        digest = hashlib.sha256()
        for i in range(720896):
            block = frame(f)
            digest.update(block)
            if i in train:
                check_frame(block,train[i])
        while f.tell()<ordinary['bytes']:
            data = f.read(min(4<<20,ordinary['bytes']-f.tell()))
            require(data,'short ordinary block')
            digest.update(data)
        require(digest.hexdigest()==ordinary['sha256'],'ordinary G prefix')
        while data:=f.read(4<<20):
            digest.update(data)
        require(digest.hexdigest()==c['variants']['G']['omat24']['sha256'],'G bytes')
    low = []
    held = {r['uid'] for r in dev.values()}
    with pin(G/'index.csv',c['index']['sha256']).open() as f:
        reader = csv.reader(f)
        require(next(reader)[:8]=='head index block frame uid parent sites low_eligible'.split(),'G ledger')
        for i in range(315276):
            row = next(reader)
            require(row[0]=='matpes' and int(row[1])==i,'MatPES index')
            if row[7]=='1':
                low.append(i)
        for i,row in enumerate(reader):
            require(row[0]=='omat24' and int(row[1])==i and row[4] not in held,'G DEV identity overlap')
            if i in train:
                require(row[4:7]==[train[i][k] for k in ('uid','parent','sites')],'G TRAIN ledger')
    require(i+1==1703885 and len(low)==132598,'G size')
    return low,list(train)


def schedule(path, digest, arm, seed):
    selected = [r for r in report.rows(pin(path,digest)) if r['arm']==arm and int(r['seed'])==seed]
    require([int(r['epoch']) for r in selected]==list(range(1,25)),'incomplete schedule')
    return [r['draw'] for r in selected]


def prepare():
    rows = probe()
    prep = load(RUN/'prepared.json',PREP)
    require(prep['control']==CONTROL,'different G controls')
    low,indices = joined(rows,prep)
    pin(GATE/'common/extxyz_dataset.hpp','a18f36747e47ce214fce8e28dfe06e9be5651f5d3d75d0c3566f6b3efbfac947')
    src = Path(__file__).with_suffix('.cpp')
    subprocess.run(['g++','-std=c++17','-O3','-pthread','-D__host__=','-D__device__=','-D__forceinline__=inline',
                    '-I'+str(GATE),str(src),'-o','scale_gap'],check=True)
    text = subprocess.check_output(['./scale_gap'],input=' '.join(map(str,low+indices)),text=True)
    fits = {}
    for line in text.splitlines():
        name,*values = line.split()
        arm,s = name.split('-')
        require(values[:24]==schedule(RUN/'scale_draw.csv',prep['draw'],arm,int(s)),'wrong RNG: '+name)
        old,added,presentations,*visits = map(int,values[24:])
        require(len(visits)==N and 0<=min(visits)<=max(visits)<=24,'invalid visits')
        fits[name] = dict(draw=values[:24],old_unseen=old,added_unseen=added,old_presentations=presentations,
                          visits=visits)
        print(name,'visits',sum(visits),'unseen',visits.count(0),flush=True)
        if arm=='M3':
            fits['X3-'+s] = fits[name]
    require(set(fits)=={f'{a}-{s}' for a in ARMS for s in SEEDS},'incomplete replay')
    counts = np.asarray([v['visits'] for v in fits.values()])
    print('common',int(np.all(counts>0,axis=0).sum()))
    save(Path('visits.json'),dict(fits=fits,pairs=PAIRS,pool=POOL,prepared=PREP,xproof=XPROOF,
                                  replay=report.sha256(src),binary=report.sha256(Path('scale_gap'))))


def signed(args, visits):
    old = load(OLD/'results/curated_e24.json',CONTROL)
    primary = load(RUN/'results/scale_e24.json',args.primary)
    prep = load(RUN/'prepared.json',PREP)
    require(primary['prepared']==PREP and primary['control']==CONTROL and
            primary['build']==old['build'] and primary['release']==prep['release'] and
            primary['draw']==prep['draw'],'wrong primary study')
    pin(DRIVER,old['build']['builds']['89']['binaries']['loup_f_forces'])
    pin(GUARD,'4a0dd66cf3efb9ea40f134ca72a54ba8c2739a70735104759d01bd8c50df91e2')
    if args.x3:
        extra = load(NEW/'results/x3_e24.json',args.x3)
        check = load(NEW/'prepared.json',extra['prepared'])
        require(extra['primary']==args.primary and extra['control']==CONTROL and extra['build']==old['build']
                and extra['boundary']==XPROOF and extra['draw']==check['draw'] and
                extra['release']==load(HOME/'loup-f3r-x3-audit-v1/audit.json',XPROOF)['manifest_sha256'],
                'wrong X3 study')
    models = {}
    for arm in ARMS if args.x3 else ARMS[:3]:
        root = {'G':OLD,'X3':NEW}.get(arm,RUN)
        for seed in SEEDS:
            name = f'{arm}-{seed}'
            folder = root/'runs'/name
            rec = (extra if arm=='X3' else primary)['fits'][name]
            if arm=='G':
                require(rec==old['fits'][name],'different G fit')
            if args.x3 and arm in ('G','M3'):
                require(rec==extra['fits'][name],'different X3 control')
            fit = load(folder/'fit.json',rec['fit_sha256'])
            hashes = fit['files']
            require(rec['final']==fit['final']==hashes['final.loupf']==hashes['epoch-24.loupf'] and
                    rec['initial']==hashes['epoch-0.loupf']==old['fits'][f'G-{seed}']['initial'] and
                    rec['log_sha256']==hashes['train.log'],'unmatched checkpoint')
            for k in ('epoch-0.loupf','epoch-24.loupf','final.loupf','command.json','train.log'):
                pin(folder/k,hashes[k])
            require(json.loads((folder/'command.json').read_text())==rec['command'],'changed recipe')
            text = (folder/'train.log').read_text()
            draws = re.findall(r'^\[Draw\] epoch=(\d+) hash=([0-9a-f]{16})$',text,re.M)
            expected = visits[name]['draw']
            require(draws==[(str(i),v) for i,v in enumerate(expected,1)] and
                    'epoch_samples=1048576 updates=98304' in text,'wrong native replay: '+name)
            if arm=='X3':
                require(expected==schedule(NEW/'scale_draw.csv',extra['draw'],arm,seed),'X3 replay')
            models[name] = folder/'final.loupf'
    return models


def idle(*,capability='8.9'):
    def query(field):
        return subprocess.check_output(['nvidia-smi','--query-'+field,'--format=csv,noheader,nounits'],
                                       text=True).strip()
    state = query('gpu=name,compute_cap,utilization.gpu,memory.free')
    other = query('compute-apps=pid,used_gpu_memory')
    print(socket.gethostname(),state,'idle' if not other else 'occupied',flush=True)
    _,sm,util,free = state.split(', ')
    if other or sm!=capability or int(util)!=0 or int(free)<14336:
        sys.exit(75)


def predict(stage, models, args):
    folder = Path(stage)
    folder.mkdir(exist_ok=True)
    pending = []
    for name,model in models.items():
        if name.startswith('X3-')!=(stage=='x3'):
            continue
        out = folder/(name+'.csv')
        cert = out.with_suffix('.json')
        signature = dict(model=report.sha256(model),driver=report.sha256(DRIVER),pool=POOL,
                         stage=args.x3 or args.primary,visits=args.audit)
        if cert.exists():
            prior = json.loads(cert.read_text())
            require(prior['signature']==signature,'unverified previous call')
            pin(out,prior['prediction'])
            continue
        require(not out.exists() and not out.with_suffix('.stderr').exists(),'unexpected prediction')
        pending.append((model,out,signature))
    require(pending,'already complete')
    # One uninterrupted guarded process tree. A non-idle sample stops the entire request.
    for i in range(3):
        if i:
            time.sleep(1)
        idle()
    cmd = ['python3','-B',GUARD,'bash','-eC','-c',
           'while (( $# )); do "$1" "$2" omat24 "$3" >"$4" 2>"$5"; shift 5; done','terminal']
    for model,out,_ in pending:
        cmd.extend([DRIVER,model,PROBE/'pool.xyz',out,out.with_suffix('.stderr')])
    rc = subprocess.run(cmd).returncode
    if rc:
        sys.exit(rc)
    for _,out,signature in pending:
        save(out.with_suffix('.json'),dict(signature=signature,host=socket.gethostname(),prediction=report.sha256(out)))


def parity(panel, rows, name, model, pred):
    """Match the historical signed sm86 long120 G predictions site by site to sm89."""
    root = HOME/'loup-f3r-mature/development/curated-e24'
    archive = load(root/'curated_development.json','45f4109e72a1aa380c787276b3c54516dd33c0d20c2c01aaafa7979af8e8fae6')
    rec = archive['fits'][name]['points']['24']
    dest = root/name/'24'
    native = load(dest/'inference.json',rec['receipt'])
    require(rec['model']==native['model']==model and native['epoch']==24 and archive['training_report']==CONTROL,
            'historical G terminal mismatch')
    source = pin(dest/'omat24.csv',native['files']['omat24.csv'])
    with source.open() as f:
        require(next(f).strip()=='# zbl=2' and next(f).strip()==report.be.cf.COLUMNS,'G force header')
        # Only the historical general endpoint. No rare, low or other reference panels.
        def general_rows():
            for line in f:
                if int(line.partition(',')[0])>=2048:
                    break
                yield line
        data = np.loadtxt(general_rows(),delimiter=',')
    expected = 1000*np.sqrt(np.mean((data[:,6:]-data[:,3:6])**2))
    require(abs(expected-rec['masks']['general']['rmse'])<1e-8,'signed general RMSE mismatch')
    which = panel.frame%2==0
    original = np.repeat([int(r['index']) for r in rows[::2]],panel.length[::2])
    matched = data[~np.isin(data[:,0],[783,1873])]
    local = np.arange(len(original))-np.repeat(np.cumsum(panel.length[::2])-panel.length[::2],panel.length[::2])
    require(np.array_equal(matched[:,0],original) and np.array_equal(matched[:,1],local)
            and np.array_equal(matched[:,2],panel.z[which])
            and np.allclose(matched[:,3:6],panel.ref[which],rtol=0,atol=1e-12),'long120 site/reference mismatch')
    delta = pred[which]-matched[:,6:]
    result = dict(archive=rec['receipt'],general=expected,
                  matched=1000*np.sqrt(np.mean((matched[:,6:]-matched[:,3:6])**2)),
                  max_abs_eVA=float(np.max(np.abs(delta))),rms_eVA=np.sqrt(np.mean(delta**2)))
    print('G parity',name,result,flush=True)
    require(result['max_abs_eVA']<1e-4 and result['rms_eVA']<1e-6,'long120 prediction mismatch')
    return result


def errors(models,args,rows):
    panel = report.pilot_panel(report.labels(PROBE/'pool.xyz'))
    lengths = panel.length.reshape(N,2)
    require(np.array_equal(lengths[:,0],lengths[:,1]) and lengths[:,0].sum()==27721 and
            np.array_equal(panel.length,[int(r['sites']) for r in rows]),'different site counts')
    proofs = {}
    arms = ARMS if args.x3 else ARMS[:3]
    sse = np.empty((len(arms),len(SEEDS),N,2))
    for a,arm in enumerate(arms):
        for j,seed in enumerate(SEEDS):
            name = f'{arm}-{seed}'
            path = Path('x3' if arm=='X3' else 'primary')/(name+'.csv')
            cert = json.loads(path.with_suffix('.json').read_text())
            require(cert['signature']==dict(model=report.sha256(models[name]),driver=report.sha256(DRIVER),
                    pool=POOL,stage=args.x3 if arm=='X3' else args.primary,visits=args.audit),'wrong signature')
            pin(path,cert['prediction'])
            with path.open() as f:
                require(next(f).strip()=='# zbl=2','changed core')
            pred = report.paired.load(path,panel)
            proofs[name] = dict(prediction=cert['prediction'],model=cert['signature']['model'],host=cert['host'])
            if arm=='G':
                proofs[name]['parity'] = parity(panel,rows,name,proofs[name]['model'],pred)
            diff = pred-panel.ref
            sse[a,j] = np.bincount(panel.frame,np.sum(diff*diff,axis=1)).reshape(N,2)
    return sse,lengths[:,0],proofs


def estimates(sse, lengths, index):
    count = lengths[index]
    per_seed = sse[:,:,index,:]
    total = per_seed.sum(axis=1)
    # Pair stays intact: one bootstrap weight for both sides, every arm and every seed.
    n = len(count)
    rng = np.random.default_rng(20261217)
    mass = np.full(n,1/n)
    draws = np.empty((10000,len(ARMS),2))
    by_pair = total.transpose(1,0,2).reshape(n,-1)
    for block in draws.reshape(50,200,len(ARMS),2):
        w = rng.multinomial(n,mass,200)
        block[:] = 1000*np.sqrt((w@by_pair).reshape(block.shape)/(9*(w@count))[:,None,None])
    pooled = 1000*np.sqrt(total.sum(axis=1)/(9*count.sum()))
    individual = 1000*np.sqrt(per_seed.sum(axis=2)/(3*count.sum()))
    def vector(v):
        return np.concatenate([v,v[...,0:1]-v[...,1:2]],axis=-1)
    def series(i,j=None):
        def contrast(v):
            return v[i] if j is None else v[i]-v[j]
        b = contrast(vector(draws).swapaxes(0,1))
        return dict(point=contrast(vector(pooled)).tolist(),by_seed=contrast(vector(individual)).tolist(),
                    interval=np.quantile(b,[.025,.975],axis=0).tolist())
    out = {arm:series(i) for i,arm in enumerate(ARMS)}
    for a,b in [('M5','G'),('M3','G'),('X3','M3')]:
        out[a+'-'+b] = series(ARMS.index(a),ARMS.index(b))
    return dict(pairs=n,sites_each=int(count.sum()),scores=out)


def analyze(args,replay,rows,models):
    sse,lengths,proofs = errors(models,args,rows)
    fits = replay.pop('fits')
    counts = np.asarray([f['visits'] for f in fits.values()])
    order = np.argsort([r['reduced_formula'] for r in rows[::2]])
    seen = order[np.all(counts[:,order]>0,axis=0)]
    require(0<len(seen)<N and np.isfinite(sse).all(),'invalid common subset or error')
    exposure = {}
    for name,f in fits.items():
        v = np.asarray(f['visits'])
        exposure[name] = dict(old_unseen=f['old_unseen'],added_unseen=f['added_unseen'],
                              old_presentations=f['old_presentations'],total=int(v.sum()),
                              unseen=int((v==0).sum()),common_total=int(v[seen].sum()),
                              histogram=np.bincount(v,minlength=25).tolist(),
                              ordered_counts_sha256=hashlib.sha256(v.astype('u1').tobytes()).hexdigest())
    full,common = estimates(sse,lengths,order),estimates(sse,lengths,seen)
    for data in (full,common):
        print(data['pairs'],data['sites_each'])
        for key,r in data['scores'].items():
            print(key,np.round(r['point'],4),np.round(np.array(r['interval'])[:,2],4))
    save(Path('scale_gap.json'),dict(**replay,control=CONTROL,primary=args.primary,x3=args.x3,audit=args.audit,
         script=report.sha256(Path(__file__)),driver=report.sha256(DRIVER),predictions=proofs,seeds=SEEDS,
         native_draws_checked=24*len(models),ordinary_pool=SIZES,exposure=exposure,
         common_indices_sha256=hashlib.sha256(np.sort(seen).astype('<u4').tobytes()).hexdigest(),
         columns_meV_A=['DEV','TRAIN','DEV-TRAIN'],full=full,common=common))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','primary','parity','x3','report'])
    cli.add_argument('--audit')
    cli.add_argument('--primary')
    cli.add_argument('--x3')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()),'private home workspace only')
    if args.stage=='prepare':
        prepare()
        return
    require(args.primary and args.audit and bool(args.x3)==(args.stage in ('x3','report')),'signed inputs required')
    rows = probe()
    replay = load(Path('visits.json'),args.audit)
    require((replay['prepared'],replay['xproof'],replay['pairs'],replay['pool'])==(PREP,XPROOF,PAIRS,POOL),
            'wrong preparation')
    models = signed(args,replay['fits'])
    if args.stage=='parity':
        sse,lengths,_ = errors(models,args,rows)
        print('Primary DEV / TRAIN component RMSE',1000*np.sqrt(sse.sum(axis=(1,2))/(9*lengths.sum())))
    elif args.stage=='report':
        analyze(args,replay,rows,models)
    else:
        predict(args.stage,models,args)


if __name__=='__main__':
    main()
