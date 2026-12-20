#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen nested OMat24 fits. Only `run` starts native jobs, inside the owner guard.

MIRAP-S and S29: arXiv:2612.16718. OMat24: arXiv:2410.12771.
FACTO-S reconstruction: arXiv:2611.03276v2 (no ACKS2 or official weights).
No external initialization, long120 data, test or validation-based selection.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import subprocess
import tarfile
import time

import numpy as np

HOME = Path('/mnt/homes/zwingel')
ROOT = HOME/'loup-f3r-ceiling-run-v1'
DATA = HOME/'loup-f3r-ceiling-v1'
PKG = HOME/'loup-f3r-kernel/recipe'
GUARD = HOME/'loupmd-s140-20261119/gpu_guard.py'
GUARD_SHA = '4a0dd66cf3efb9ea40f134ca72a54ba8c2739a70735104759d01bd8c50df91e2'
GATE = Path('tools/loup_f_gate1/bin')
TOOLS = ('loup_f_train','loup_f_forces')
SEEDS = (42,43,44)
TIERS = (16384,2048,256)
BATCH,STEPS = 128,4096
GEOMETRY = ('--s1-kind 3 --s1-regime 1 --p-dim 14 --sw-mode 2 --coll 0 --tail-k 0 --tail-rc 5.5 '
            '--basis-r2 1 --warp1 0 --warp2 0 --zbl 2 --rc1 5.2 --rc2 5.2 --shell-phase 4 --H1 64 '
            '--H-exp 16 --k2 6 --message-pass 0 --spline-knots 16 --site-rank 16 --refine 0 '
            '--pair-noise 0.1 --ordered 1 --chemical-mix 4 --tensor-rank 0 --site-joint 1 --angular-transport 0').split()


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def pinned(path,digest):
    require(sha(path)==digest,f'Changed {path}')
    return path


def read(path,digest):
    return json.loads(pinned(path,digest).read_text())


def save(path,data):
    with path.open('x') as out:
        json.dump(data,out,allow_nan=False,indent=2,sort_keys=True)
        out.write('\n')
    print(path,sha(path),flush=True)


def recipe(code):
    weight,normal = code in 'WPX',code in 'NPX'
    return dict(shape='absolute' if code in 'RPX' else 'squared',stress_unit='virial-atom' if normal else 'stress',
                force_reduction='atoms' if normal else 'frame',force_sites=0 if normal else 12,
                wE=20 if weight else 1,wF=20,wS=5 if weight else 100,clip=1,
                soap_refresh=8 if code in 'OX' else 32,soap_lr_mult=1 if code=='A' else 1.5)


def cells(n,seed):
    # Complete the preregistered C/P pair before orthogonal ablations; alternate order.
    for i,code in enumerate('CPWRNOAX' if n==16384 else 'CP'):
        for arch in ('BS' if (i+seed)%2==0 else 'SB'):
            yield f'{arch}-{code}-{n}-{seed}',arch,code


def fnv(ids):
    h = 14695981039346656037
    for i in ids:
        h = ((h^i)*1099511628211) & ((1<<64)-1)
    return f'{h:016x}'


def draws(n,seed):
    """Independent SplitMix64/Fisher–Yates replay (common/extxyz_dataset.hpp)."""
    order = list(range(n))
    epochs = STEPS*BATCH//n
    z = np.arange(1,(n-1)*epochs+1,dtype=np.uint64)
    z *= 0x9e3779b97f4a7c15
    z += seed+777
    z ^= z>>30
    z *= 0xbf58476d1ce4e5b9
    z ^= z>>27
    z *= 0x94d049bb133111eb
    z ^= z>>31
    rows = z.reshape(epochs,n-1)
    rows %= np.arange(n,1,-1,dtype=np.uint64)
    result = []
    for row in rows:
        for i,j in zip(range(n-1,0,-1),row.tolist(),strict=True):
            order[i],order[j] = order[j],order[i]
        result.append(fnv(order))
    return result


def panel(manifest,stem):
    m = manifest['files']
    for ext in ('.csv','.xyz'):
        name = stem+ext
        path = pinned(DATA/name,m[name]['sha256'])
        require(path.stat().st_size==m[name]['bytes'],'Panel size')
    with (DATA/(stem+'.csv')).open(newline='') as f:
        rows = list(csv.DictReader(f))
    n = 2048 if stem=='eval' else int(stem.split('-')[1])
    info = m[stem+'.xyz']
    require(n==len(rows)==info['frames'] and sum(int(r['sites']) for r in rows)==info['sites'] and
            all(int(r['frame'])==i for i,r in enumerate(rows)),'Panel order/size mismatch')
    return rows


def dataset(data):
    m = read(DATA/'manifest.json',data)
    species = m['species']
    require(m['protocol']=='T-ceiling-v1' and m['head']=='omat24' and m['frame_weight']==1 and
            m['epochs_are_permutations'] and len(species)==len(set(species))==77 and
            0<min(species)<=max(species)<=89,'Wrong nested TRAIN contract')
    large = panel(m,'fit-16384')
    test = panel(m,'eval')
    for k in ('uid','parent','reduced_formula','frame_sha256'):
        require(len({r[k] for r in large+test})==len(large)+len(test),'Repeated '+k)
    require({r['stem'] for r in test}.isdisjoint(r['stem'] for r in large),'Leaked monitor stem')
    for n in TIERS[1:]:
        name = f'fit-{n}'
        small = panel(m,name)
        require(all(r['uid']==large[i]['uid'] and r['frame_sha256']==large[i]['frame_sha256']
                    for i,r in enumerate(small)),'Not nested')
        info = m['files'][name+'.xyz']
        with (DATA/'fit-16384.xyz').open('rb') as f:
            require(hashlib.sha256(f.read(info['bytes'])).hexdigest()==info['sha256'],'Changed prefix bytes')
    return m


def package(pin,sums,qa,*,pkg=PKG):
    manifest = pinned(pkg/'sha256sums',sums)
    files = {path:d for d,path in (line.split() for line in manifest.read_text().splitlines())}
    archive = pinned(pkg/'source.tar',files['source.tar'])
    with tarfile.open(archive,'r:') as tar:
        require(tar.pax_headers.get('comment')==pin,'Wrong native source')
    pinned(pkg/'qa/receipt.json',qa)
    binaries = {}
    for sm in ('86','89'):
        binaries[sm] = {}
        for tool in TOOLS:
            key = str(Path('src'+sm)/GATE/tool)
            pinned(pkg/key,files[key])
            binaries[sm][tool] = files[key]
    return dict(pin=pin,sums=sums,qa=qa,source=files['source.tar'],binaries=binaries)


def prepare(args):
    m = dataset(args.data)
    build = package(args.pin,args.sums,args.qa)
    orders = {f'{n}-{s}':draws(n,s) for n in TIERS for s in SEEDS}
    (ROOT/'anchors').mkdir()
    (ROOT/'runs').mkdir()
    save(ROOT/'orders.json',orders)
    save(ROOT/'prepared.json',dict(data=args.data,species=m['species'],build=build,orders=sha(ROOT/'orders.json'),
         runner=sha(Path(__file__)),names=[a for n in TIERS for s in SEEDS for a,_,_ in cells(n,s)]))


def checkpoint(path,version,species,*,heads=('omat24',)):
    size = {42:2592,44:2608,46:2624,47:2632,48:2640}[version]
    with path.open('rb') as f:
        require(f.read(16)==struct.pack('<8sII',f'LOUPFV{version}'.encode(),version,size),'Wrong architecture')
        cfg = f.read(size)
        count,nh = len(species),len(heads)
        require(struct.unpack_from(f'<{2+count}i',cfg)==(count,nh,*species),'Changed vocabulary')
        require(f.read(4)==struct.pack('<I',nh),'Wrong head count')
        for label in heads:
            head = struct.pack(f'<I{len(label)}sd',len(label),label.encode('ascii'),1.)
            require(f.read(len(head))==head,'Wrong head order or weight')
        require(f.read(4)==struct.pack('<I',nh*count),'Wrong E0 size')
        baseline = f.read(nh*count*8)
        require(np.isfinite(np.frombuffer(baseline,'<f8')).all(),'Nonfinite E0')
        stats = b''
        if version in (46,47):
            features = 119 if version==46 else 393
            stats = f.read(2*features*8)
            a = np.frombuffer(stats,'<f8')
            require(np.isfinite(a).all() and (a[features:]>0).all(),'Invalid S12')
        width, = struct.unpack('<I',f.read(4))
        if version in (47,48):
            require(struct.unpack_from(f'<{count}i',cfg,364)==(4,)*count,'Different angular truncation')
        if version==47:
            require(tuple(struct.unpack_from('<i',cfg,k)[0] for k in (720,748,804,2616,2624))==(6,3,256,0,1)
                    and width==1400448+(264+649*nh)*count,'Wrong MIRAP-M geometry or layout')
        if version==48:
            require(struct.unpack_from('<4i',cfg,720)==(7,0,0,0) and struct.unpack_from('<i',cfg,748)==(4,)
                    and tuple(struct.unpack_from('<i',cfg,k)[0] for k in range(2584,2633,8))==(0,0,0,0,0,0,1)
                    and width==4251136+nh*(1920+2*count),'Wrong FACTO-S geometry or layout')
        offset = f.tell()
    require(width>0 and path.stat().st_size==offset+16*width,'Checkpoint length')
    w = np.memmap(path,mode='r',dtype='<f8',offset=offset,shape=(2,width))
    require(np.isfinite(w).all(),'Nonfinite model')
    return dict(config=hashlib.sha256(cfg).hexdigest(),e0=hashlib.sha256(baseline).hexdigest(),
                stats=hashlib.sha256(stats).hexdigest() if stats else None,width=width),w


def commands(n,seed,sm,arch,code,*,pkg=PKG):
    folder = pkg/('src'+sm)/GATE
    key = f'{n}-{seed}'
    common = [str(folder/TOOLS[0]),'--train-head',f'omat24={DATA}/fit-{n}.xyz','--seed',str(seed),
              '--batch',str(BATCH),'--data-threads','4','--timing']
    if arch is None:
        return common+['--init-only','--save-ckpt','anchor.loupf',*GEOMETRY]
    policy = recipe(code)
    visits = STEPS*BATCH//n
    train = common+['--load-ckpt',str(ROOT/'anchors'/key/'anchor.loupf'),'--valid-head',f'omat24={DATA}/eval.xyz',
        {'B':'--ace-backbone','S':'--mirap-s','M':'--mirap-m','F':'--facto-s'}[arch],'1',
        '--draw-seed',str(seed),'--epochs',str(visits),
        '--eval-every','4' if visits==32 else '32','--lr','.003','--lr-final','.0001','--ema','.98',
        '--soap-center','--soap-audit','--save-ckpt','final.loupf','--save-epoch','32','--save-epochs','epoch-']
    for k,v in policy.items():
        if k!='clip':
            train += ['--loss-shape' if k=='shape' else '--'+k.replace('_','-'),str(v)]
    result = {'train':train}
    for epoch in sorted({32,visits}):
        model = 'epoch-32.loupf' if epoch==32 else 'final.loupf'
        for side,xyz in [('fit',f'fit-{n}.xyz'),('eval','eval.xyz')]:
            tag = f'E{epoch}-{side}'
            cmd = [str(folder/TOOLS[1]),model,'omat24',str(DATA/xyz)]
            if arch=='B' and n==16384 and code in 'CP':
                cmd += ['--energy-residuals',tag+'-energy.csv']
            result[tag] = cmd
    return result


def fields(text,tag):
    return [dict(v.split('=',1) for v in m.split()) for m in re.findall(rf'^\[{tag}\] (.+)$',text,re.M)]


def curves(text,n,seed,arch,code,sites,order):
    visits = STEPS*BATCH//n
    stride = 4 if n==16384 else 32
    epochs = [1,*range(stride,visits+1,stride)]
    markers = [f'train={n} valid=2048 test=0',f'[S1] ACE backbone={int(arch=="B")}',
               '[S1] ACE high=0','[SOAP] centered projected variance','[Checkpoint] Saved final.loupf [OK]',
               f'[Budget] pair_context=0 message_pass=0 epoch_samples={n} updates={STEPS}',
               f'[Schedule] seed={seed} draw_seed={seed} active_caution=0']
    require(all(v in text for v in markers) and '[Data] standardization_s=' not in text and
            ('[S1] MIRAP-S=1' in text)==(arch=='S') and
            ('[S1] MIRAP-M=1' in text)==(arch=='M') and
            ('[S1] FACTO-S=1' in text)==(arch=='F'),'Missing path/optimizer marker')
    require(fields(text,'Recipe')==[{k:str(v) for k,v in recipe(code).items()}],'Changed objective or optimizer')
    require(fields(text,'Snapshot')==[dict(epoch=str(e),updates=str(e*n//BATCH),path=f'epoch-{e}.loupf')
                                    for e in (0,32)],'Wrong saved epochs')
    if arch in ('S','M'):
        norm, = fields(text,'MIRAP')
        require((norm['frames'],norm['atoms'],norm['hash'])==(str(n),str(sites),fnv(range(n))),'Wrong S12 population')
    require([(int(r['epoch']),r['hash']) for r in fields(text,'Draw')]==list(enumerate(order,1)),
            'Incomplete or unequal training permutations')
    metrics = re.findall(r'(Train|Valid) Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(r[0],r[1],int(r[5])) for r in metrics]==[('Valid','omat24',2048)]+
            [('Train','omat24',n),('Valid','omat24',2048)]*len(epochs) and
            all(0<=float(v)<math.inf for r in metrics for v in r[2:5]),'Missing or nonfinite head metrics')
    def scores(i):
        return dict(zip('EFS',map(float,metrics[i][2:5])))
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    rows = []
    for i,(epoch,work,audit,(e,loss)) in enumerate(zip(epochs,fields(text,'Work'),fields(text,'SOAP-Audit'),losses,strict=True)):
        row = {k:int(work[k]) for k in ('epoch','updates','structures','atoms','s1_edges','s2_edges','tail_edges')}
        require(epoch==int(e)==int(audit['epoch'])==row['epoch'] and row['updates']*BATCH==row['structures']==epoch*n
                and row['atoms']==epoch*sites and row['s1_edges']>0 and row['tail_edges']==0 and
                row['s2_edges']==(row['s1_edges'] if arch=='B' else 0) and 0<=float(loss)<math.inf and
                int(audit['guarded'])==int(audit['excess_blocks'])==0 and int(audit['total_blocks'])>0 and
                (rows[-1]['train_s'] if rows else 0)<float(work['train_s'])<math.inf,'Wrong work, loss or SOAP audit')
        rows.append(dict(**row,loss=float(loss),train_s=float(work['train_s']),fit=scores(2*i+1),eval=scores(2*i+2)))
    return rows


def audit(folder,anchor,model,n,seed,arch,code,p,m,order):
    version = {'B':44,'S':46,'M':47,'F':48}[arch]
    initial,w = checkpoint(folder/'epoch-0.loupf',version,p['species'])
    require(initial['e0']==anchor['e0'] and np.array_equal(w[0],w[1]),'Changed reference or initial EMA')
    if arch=='B':
        require(np.array_equal(w[:,:anchor['width']],model) and not w[:,-128*80:].any(),'Wrong V42 growth')
    elif arch=='F':
        count = len(p['species'])
        readout = w[:,4251136:-2*count]
        require(readout.any() and (w[:,-2*count:-count]==1).all() and not w[:,-count:].any(),
                'Wrong FACTO-S readout, scale or shift initialization')
    else:
        hidden,features = (128,119) if arch=='S' else (256,393)
        require(not w[:,-len(p['species'])*(hidden+features):].any(),'Changed initial MIRAP readouts')
    for file in ('epoch-32.loupf','final.loupf'):
        header,trained = checkpoint(folder/file,version,p['species'])
        require(header==initial and all(not np.array_equal(a,b) for a,b in zip(w,trained)),'Inactive training or changed stats')
        if arch=='B':
            require(all(r[-128*80:].any() for r in trained),'Inactive ACE mixer')
        elif arch=='F':
            require(all(not np.array_equal(a,b[4251136:-2*count]) for a,b in zip(readout,trained)),
                    'Inactive FACTO-S readout')
        else:
            require(all(r[-len(p['species'])*features:].any() for r in trained),'Inactive MIRAP linear readout')
    text = (folder/'train.log').read_text()
    curve = curves(text,n,seed,arch,code,m['files'][f'fit-{n}.xyz']['sites'],order)
    return initial,curve


def idle():
    def smi(query):
        return subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],text=True).strip()
    gpu = smi('gpu=name,uuid,driver_version,compute_cap')
    available,util = map(int,smi('gpu=memory.free,utilization.gpu').split(','))
    free = int(re.search(r'^MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text(),re.M)[1])*1024
    pids = smi('compute-apps=pid')
    print('ADMISSION',gpu,available,util,free,pids,flush=True)
    if pids or util or available<14336 or free<16*1024**3:
        raise SystemExit(75)
    return gpu


def execute(folder,cmd,out):
    with (folder/out).open('xb') as stdout,(folder/(out+'.stderr')).open('xb') as stderr:
        subprocess.run(cmd,cwd=folder,stdout=stdout,stderr=stderr,check=True)


def admit(args,p):
    # The guard is the direct parent; it kills this whole process group on contention.
    require(str(GUARD).encode() in Path(f'/proc/{os.getppid()}/cmdline').read_bytes().split(b'\0'),'Owner guard required')
    host = platform.node().split('.')[0]
    require(host==args.host and host in ('leto','leeloo','trillian','coraline','murphy'),'Unapproved workstation')
    gpu = idle()
    sm = gpu.rsplit(', ',1)[1].replace('.','')
    require(sm in p['build']['binaries'] and gpu==args.gpu,'Unapproved GPU identity')
    for _ in range(2):
        time.sleep(1)
        require(idle()==gpu,'Changed accelerator')
    return host,gpu,sm


def run(args,p,m,orders):
    host,gpu,sm = admit(args,p)
    n,seed = args.n,args.seed
    key = f'{n}-{seed}'
    directory = ROOT/'anchors'/key
    directory.mkdir()
    start = commands(n,seed,sm,None,None)
    save(directory/'command.json',start)
    execute(directory,start,'init.log')
    anchor,model = load_anchor(directory,n,seed,sm,p)
    anchor_digest = sha(directory/'anchor.loupf')
    run_group(ROOT,PKG,cells(n,seed),args,p,m,orders[key],(host,gpu,sm),anchor,model,anchor_digest)


def run_group(root,pkg,group,args,p,m,order,identity,anchor,model,anchor_digest):
    host,gpu,sm = identity
    n,seed = args.n,args.seed
    for name,arch,code in group:
        time.sleep(1)
        require(idle()==gpu,'Device changed')
        folder = root/'runs'/name
        folder.mkdir()
        cmd = commands(n,seed,sm,arch,code,pkg=pkg)
        save(folder/'commands.json',cmd)
        print('LAUNCH',name,flush=True)
        train = cmd['train']
        if arch=='F':
            train = ['/usr/bin/time','-f','%e %M','-o','usage.txt',*train]
        execute(folder,train,'train.log')
        header,curve = audit(folder,anchor,model,n,seed,arch,code,p,m,order)
        for tag,argv in cmd.items():
            if tag!='train':
                execute(folder,argv,tag+'.csv')
        files = {f.name:sha(f) for f in folder.iterdir()}
        require(n!=16384 or files['epoch-32.loupf']==files['final.loupf'],'Not terminal EMA')
        save(folder/'fit.json',dict(name=name,arch=arch,recipe=code,n=n,seed=seed,prepared=args.prepared,
             host=host,gpu=gpu,sm=sm,files=files,curve=curve,anchor=anchor_digest,header=header))
        print('FINISHED',name,curve[-1],flush=True)


def load_anchor(directory,n,seed,sm,p):
    require(json.loads((directory/'command.json').read_text())==commands(n,seed,sm,None,None),'Wrong initialization')
    text = (directory/'init.log').read_text()
    require('[InitOnly] epoch=0 updates=0 path=anchor.loupf' in text and f'train={n} valid=0 test=0' in text
            and '[Data] standardization_s=' in text and '[S1] Site joint=1' in text,
            'Initialization not TRAIN only')
    h,model = checkpoint(directory/'anchor.loupf',42,p['species'])
    require(np.array_equal(model[0],model[1]),'Not initial EMA')
    return h,model


def review(prepared,p,m,orders,*,root=ROOT,pkg=PKG,tiers=TIERS,group=cells,architectures='BS'):
    fits,anchors = {},{}
    for n in tiers:
        e0 = set()
        for seed in SEEDS:
            key = f'{n}-{seed}'
            device = None
            starts,geometry = {},{}
            for name,arch,code in group(n,seed):
                folder = root/'runs'/name
                path = folder/'fit.json'
                fit = json.loads(path.read_text())
                files,sm = fit['files'],fit['sm']
                require([fit[k] for k in ('name','arch','recipe','n','seed','prepared')]==[name,arch,code,n,seed,prepared],
                        'Wrong fit contract')
                identity = (fit['host'],fit['gpu'],sm)
                if device is None:
                    device = identity
                    directory = ROOT/'anchors'/key
                    anchor,model = load_anchor(directory,n,seed,sm,p)
                    anchors[key] = {f.name:sha(f) for f in directory.iterdir()}
                    e0.add(anchor['e0'])
                require(device==identity and fit['anchor']==anchors[key]['anchor.loupf'],'Changed initial state or host')
                for file,digest in files.items():
                    pinned(folder/file,digest)
                cmd = commands(n,seed,sm,arch,code,pkg=pkg)
                require(json.loads((folder/'commands.json').read_text())==cmd,'Changed invocation')
                for tag,argv in cmd.items():
                    if tag!='train':
                        require(tag+'.csv' in files and (len(argv)==4 or argv[-1] in files),'Missing inference')
                signature = audit(folder,anchor,model,n,seed,arch,code,p,m,orders[key])
                require(signature==(fit['header'],fit['curve']) and
                        starts.setdefault(arch,files['epoch-0.loupf'])==files['epoch-0.loupf'],'Unpaired fit or altered metrics')
                work = [(r['s1_edges'],r['s2_edges']) for r in fit['curve']]
                require(geometry.setdefault(arch,work)==work and
                        (n!=16384 or files['epoch-32.loupf']==files['final.loupf']),'Different graph or snapshot')
                if arch=='F':
                    wall,rss = (folder/'usage.txt').read_text().split()
                    require('usage.txt' in files and fit['curve'][-1]['train_s']<=float(wall)<math.inf and
                            int(rss)>0,'Missing elapsed time or process peak RSS')
                fits[name] = sha(path)
            require(set(starts)==set(architectures),'Missing architecture')
        require(len(e0)==1,'Different E0 within tier')
    require(set(p['names'])==set(fits),'Incomplete study')
    return dict(data=p['data'],prepared=prepared,build=p['build'],anchors=anchors,fits=fits)


def report(prepared,p,m,orders):
    release = review(prepared,p,m,orders)
    require(len(release['fits'])==72,'Incomplete B/S study')
    (ROOT/'results').mkdir()
    save(ROOT/'results/ceiling.json',release)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    pre = sub.add_parser('prepare')
    for key in ('data','pin','sums','qa'):
        pre.add_argument(key)
    launch = sub.add_parser('run')
    launch.add_argument('prepared')
    launch.add_argument('n',type=int,choices=TIERS)
    launch.add_argument('seed',type=int,choices=SEEDS)
    launch.add_argument('host')
    launch.add_argument('gpu')
    sub.add_parser('report').add_argument('prepared')
    args = cli.parse_args()
    require(Path.cwd()==ROOT and os.environ['TMPDIR']==str(ROOT) and os.environ['HOME']==str(ROOT),'Private workspace')
    require(args.stage=='run' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only phase')
    pinned(GUARD,GUARD_SHA)
    if args.stage=='prepare':
        prepare(args)
        return
    p = read(ROOT/'prepared.json',args.prepared)
    pinned(Path(__file__),p['runner'])
    orders = read(ROOT/'orders.json',p['orders'])
    build = p['build']
    require(build==package(build['pin'],build['sums'],build['qa']),'Different build')
    if args.stage=='run':
        m = read(DATA/'manifest.json',p['data'])
        for stem in ('eval',f'fit-{args.n}'):
            pinned(DATA/(stem+'.xyz'),m['files'][stem+'.xyz']['sha256'])
        run(args,p,m,orders)
    else:
        report(args.prepared,p,dataset(p['data']),orders)


if __name__=='__main__':
    main()
