#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""T24 P transfer on signed BT/MT epoch zeros. No growth or control refits."""
import csv
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import time

from mt72 import portable
from mt import model as mirap, COUNT
from rotate import (STATIONS, HEADS, WIDTH, anchor, model, require, fields, digests,
                    stamps, g, pre, sp, scale, sha256, save)
from s29_bridge import RECIPE, RECIPE_SUMS, CONTROLS, QA, PROOF, M5

BRIDGE = 'cf25fab9f1f3761fe7f17fd188b4ee43b7dc4f6b4cd73180f7efbd625e9a7bb1'
SCORE = 'ebc94599940151e4210d18cc77258f1653fe469d41ea778eaea2fb75e1b4d9bc'
NESTED = '28bf079bf885ae65c3406c08559cec3a13e81136e31ba04b6d9648cac718b760'
ORDER = {'trillian':['BT','MT'], 'leto':['MT','BT'], 'leeloo':['BT','MT']}
STREAM = ('draw','uid_fnv','parent_fnv','low_fnv','slot_fnv')
BANNER = ('[Recipe] shape=absolute stress_unit=virial-atom force_reduction=atoms force_sites=0 '
          'wE=20 wF=20 wS=5 clip=1 soap_refresh=32 soap_lr_mult=1.5')


def history(root,arm):
    tag, pin, _ = CONTROLS[arm]
    path = root.parent/f'loup-f3r-{tag}-e24/results/{tag}_e24.json'
    old = g.checked(path,pin)
    table = path.with_suffix('.csv')
    require(old['release']==M5 and old['proof']==PROOF and old['epochs']==24 and
            old['table_sha256']==sha256(table),'Invalid historical T24')
    curves = {}
    with table.open() as f:
        for row in csv.DictReader(f):
            if row['arm']==arm:
                curves.setdefault(int(row['seed']),[]).append(row)
    require(set(curves)=={42,43,44} and all(len(c)==24 for c in curves.values()),'Missing T24 control')
    return old,curves


def package(root):
    pkg = root.parent/'loup-f3r-kernel/recipe'
    require(sha256(pkg/'sha256sums')==RECIPE_SUMS,'Recipe release changed')
    sums = {k:v for v,k in (s.split() for s in (pkg/'sha256sums').read_text().splitlines())}
    archive = root/'source.tar'
    require(archive.samefile(pkg/'source.tar') and sha256(archive)==sums['source.tar'] and
            sha256(pkg/'qa/receipt.json')==sums['qa/receipt.json']==QA,'Wrong recipe package')
    with tarfile.open(archive) as tar:
        require(tar.pax_headers.get('comment')==RECIPE,'Wrong release pin')
    builds = {}
    for sm in ('86','89'):
        src = root/f'src{sm}'
        require(src.samefile(pkg/src.name),'Not using published build')
        hashes = {k:sha256(src/pre.GATE/'bin'/k) for k in g.angular.TARGETS}
        require(all(v==sums[f'{src.name}/{pre.GATE.as_posix()}/bin/{k}'] for k,v in hashes.items()),
                'Changed native executable')
        builds[sm] = dict(binaries=hashes)
    return dict(pin=RECIPE,archive=sums['source.tar'],package=str(pkg),sha256sums=RECIPE_SUMS,
                builds=builds,qa=QA,bridge=BRIDGE)


def state(path,ref,arm,initial):
    if arm=='MT':
        return mirap(path,ref,initial)
    require(arm=='BT','Not a T24 treatment')
    return model(path,ref,'B',initial)


def command(root,sm,ref,arm):
    cmd = ref['command'][:-2]
    growth = '--mirap-s' if arm=='MT' else '--ace-backbone'
    require(ref['command'][-2:]==[growth,'1'] and cmd[cmd.index('--epochs')+1]=='24','Wrong historical flags')
    cmd[0] = str(root/f'src{sm}'/pre.GATE/'bin/loup_f_train')
    for option,value in [('--wE','20'),('--wS','5'),('--force-sites','0'),('--load-ckpt',ref['zero'])]:
        require(cmd.count(option)==1,'Ambiguous prior option')
        cmd[cmd.index(option)+1] = value
    return cmd+['--loss-shape','absolute','--force-reduction','atoms','--stress-unit','virial-atom']


def verify_inputs(root,manifest):
    before = stamps(root,manifest)
    sp.verify_data(root,manifest)
    require(before==stamps(root,manifest),'TRAIN or VALID changed while hashing')
    return portable(before)


def prepare(root):
    require(not (root/'prepared.json').exists(),'Root already sealed')
    bridge = g.checked(root.parent/'loup-f3r-t24-bridge/bridge.json',BRIDGE)
    score = g.checked(root.parent/'loup-f3r-mature/development/nested-v1/ceiling_score.json',SCORE)
    nested = g.checked(root.parent/'loup-f3r-ceiling-run-v1/results/ceiling.json',NESTED)
    require(bridge['passed'] and score['training']==NESTED and score['qa']['fits']==72 and
            score['transfer']['numeric_condition'] and len(nested['fits'])==72,'Transfer not eligible')
    info = package(root)
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',M5)
    identities = verify_inputs(root,manifest)
    records = {a:history(root,a) for a in CONTROLS}
    bt,mt = (records[a][0] for a in ('BT','MT'))
    graph = g.checked(root/'census.json',mt['graph'])
    commands,starts = {},{}
    for host,order in ORDER.items():
        seed = STATIONS[host][0]
        ref = anchor(root,seed)
        for arm in order:
            name = f'{arm}-{seed}'
            old = records[arm][0]
            fit = old['fits'][name]
            zero = Path(old['root'])/'runs'/name/'epoch-0.loupf'
            require(sha256(zero)==fit['initial'] and sha256(ref)==fit['plan']['initial_G'] and
                    state(zero,ref,arm,True)==(fit['header'],fit['init']),'Wrong initial identity')
            starts[name] = dict(origin=str(zero),sha256=fit['initial'])
            commands[name] = command(root,fit['plan']['sm'],dict(fit,zero=str(zero)),arm)
        for x,y in zip(records['BT'][1][seed],records['MT'][1][seed],strict=True):
            require(all(x[k]==y[k] for k in ('epoch','updates','structures','atoms',*STREAM)),
                    'Ordered T histories differ')
        require(bt['fits'][f'BT-{seed}']['plan']['host']==host and
                all(bt['fits'][f'BT-{seed}']['header'][k]==mt['fits'][f'MT-{seed}']['header'][k]
                    for k in ('species','e0_sha256')),'Wrong historical pairing')
    frozen = dict(epochs=24,recipe='P',orders=ORDER,starts=starts,controls={k:v[1] for k,v in CONTROLS.items()},
                  score=SCORE,nested=NESTED,bridge=BRIDGE)
    save(root/'frozen.json',frozen)
    save(root/'build.json',info)
    keys = ('release','boundary','proof','draw','uptake','hist','curation','control','graph')
    prepared = dict(**frozen,commands=commands,inputs=identities,build=sha256(root/'build.json'),
                    runner=sha256(Path(__file__)),preflight=sha256(Path(pre.__file__)),
                    frozen=sha256(root/'frozen.json'),capacity=graph['capacity'],**{k:mt[k] for k in keys})
    save(root/'prepared.json',prepared)
    print('PREPARED',sha256(root/'prepared.json'),prepared['runner'],prepared['build'],flush=True)


def plan(root,p,info,host,arm):
    seed = STATIONS[host][0]
    bt = history(root,'BT')[0]['fits'][f'BT-{seed}']['plan']
    name = f'{arm}-{seed}'
    require(bt['host']==host and arm in ORDER[host],'Wrong host or arm')
    return dict(bt,arm=arm,architecture=arm[0],md=RECIPE,source=info['archive'],recipe='P',
                binaries=info['builds'][str(bt['sm'])]['binaries'],prepared=sha256(root/'prepared.json'),
                start=p['starts'][name]['sha256'],origin=p['starts'][name]['origin'],
                **{k:p[k] for k in ('runner','build','preflight','frozen','bridge','score','graph')})


def metrics(folder,arm):
    root = folder.parents[1]
    spec = sp.load(folder/'plan.json')
    seed = spec['seed']
    old,curves = history(root,arm)
    prior = old['fits'][folder.name]
    ref = anchor(root,seed)
    require(folder.name==f'{arm}-{seed}' and spec['arm']==arm and spec['recipe']=='P' and
            sha256(ref)==spec['initial_G'] and sha256(folder/'epoch-0.loupf')==spec['start']==prior['initial'],
            'Wrong arm or changed historical epoch zero')
    header,init = state(folder/'epoch-0.loupf',ref,arm,True)
    last,terminal = state(folder/'final.loupf',ref,arm,False)
    require(header==last==prior['header'] and init==prior['init'] and
            all(init[k][i]!=terminal[k][i] for k in init for i in range(2)),'Changed metadata or inactive parameters')
    text = (folder/'train.log').read_text()
    count = WIDTH['B'] if arm=='BT' else COUNT
    marker = '[S1] ACE backbone=1' if arm=='BT' else '[S1] MIRAP-S=1'
    require(all(v in text for v in (g.BALANCE, f"Loaded checkpoint {spec['origin']} ",marker,
        '[Mode] resume training from --load-ckpt (explicit --epochs 24)',
        f'params={count} | train=5000000 valid=1024 test=0','[SOAP] centered projected variance',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=98304',
        '[Parent] mode=rotate anchor=1474560 parents=1474556 eligible=4137311 excluded=318088 period=24',
        '[Checkpoint] Saved final.loupf [OK]')) and re.findall(r'^\[Recipe\] .*$',text,re.M)==[BANNER] and
        'normalization_s=' not in text and 'standardization_s=' not in text,'Wrong recipe, sampler or recalibration')
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(25)],'Wrong P snapshots')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(v[0],v[4]) for v in valid]==[(h,'512') for h in HEADS]*25 and
            all(0<=float(x)<math.inf for v in valid for x in v[1:4]),'Missing or nonfinite monitor')
    def heads(i):
        return {v[0]:dict(zip('EFS',map(float,v[1:4]))) for v in valid[2*i:2*i+2]}
    initial = heads(0)
    require(all(abs(initial[h][k]-prior['initial_valid'][h][k])<=(.0011 if k=='S' else .0101)
                for h in HEADS for k in 'EFS'),'Initial VALID disagreement')
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for row,w,d,parent,(ep,loss) in zip(curves[seed],fields(text,'Work'),fields(text,'Draw'),
                                      fields(text,'ParentDraw'),losses,strict=True):
        i = len(curve)+1
        work = {k:int(w[k]) for k in g.train.WORK}
        clock = float(w['train_s'])
        require(i==int(ep)==int(d['epoch'])==int(parent['epoch'])==work['epoch'] and
                all(work[k]==int(row[k]) for k in work) and row['draw']==d['hash'] and
                row['parent_fnv']==parent['parent'] and (curve[-1]['train_s'] if curve else 0)<clock<math.inf and
                0<=float(loss)<math.inf,f'Wrong T24 draw, graph, loss or timing {folder.name} E{i}')
        curve.append(dict(work,**{k:row[k] for k in STREAM},train_s=clock,loss=float(loss),valid=heads(i)))
    return dict(header=header,init=init,terminal=terminal,initial_valid=initial,curve=curve)


def approved(root,pin):
    p = g.checked(root/'prepared.json',pin)
    info = g.checked(root/'build.json',p['build'])
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',M5)
    require(sha256(Path(__file__))==p['runner'] and sha256(Path(pre.__file__))==p['preflight'] and
            sha256(root/'frozen.json')==p['frozen'] and info==package(root) and
            p['bridge']==BRIDGE and p['score']==SCORE and portable(stamps(root,manifest))==p['inputs'],
            'Changed signed build or inputs')
    return p,info,manifest


def fit(root,p,info,manifest):
    host = platform.node().split('.')[0]
    seed = STATIONS[host][0]
    stamp = stamps(root,manifest)
    # A complete prior arm is immutable; only a previously unstarted arm may launch.
    for arm in ORDER[host]:
        name = f'{arm}-{seed}'
        folder = root/'pending'/name
        dest = root/'runs'/name
        spec = plan(root,p,info,host,arm)
        cmd = p['commands'][name]
        require(not dest.exists() and not folder.exists() and stamps(root,manifest)==stamp and
                sha256(Path(spec['origin']))==spec['start'] and sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'],
                'Changed input or occupied fit path')
        mem = scale.hardware(spec,p['capacity'])
        if mem['util_pct'] or subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                                         '--format=csv,noheader'],text=True).strip():
            raise SystemExit(75)
        folder.mkdir()
        save(folder/'plan.json',spec)
        save(folder/'command.json',cmd)
        print('LAUNCH',host,folder,flush=True)
        begin = time.perf_counter()
        with (folder/'train.log').open('xb') as out,(folder/'train.stderr').open('xb') as err:
            subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],
                           cwd=folder,stdout=out,stderr=err,check=True)
        wall = time.perf_counter()-begin
        record = metrics(folder,arm)
        files = digests(folder)
        require(stamps(root,manifest)==stamp and all(f'epoch-{i}.loupf' in files for i in range(25)) and
                files['epoch-24.loupf']==files['final.loupf'],'Changed inputs or terminal mismatch')
        mem['peak_kib'] = int((folder/'peak_kib').read_text())
        save(folder/'fit.json',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=mem,inputs=stamp))
        folder.rename(dest)
        print('READY',dest,files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def report(root,p,info,manifest):
    require(verify_inputs(root,manifest)==p['inputs'],'Changed data release')
    fits,rows = {},[]
    for host,order in ORDER.items():
        seed = STATIONS[host][0]
        for arm in order:
            name = f'{arm}-{seed}'
            folder = root/'runs'/name
            spec,cmd,receipt = [sp.load(folder/f'{x}.json') for x in ('plan','command','fit')]
            files = receipt['files']
            require(spec==plan(root,p,info,host,arm) and cmd==p['commands'][name] and
                    portable(receipt['inputs'])==p['inputs'] and files['epoch-24.loupf']==files['final.loupf']==receipt['final'] and
                    all(files[k]==sha256(folder/k) for k in files),'Changed training evidence')
            record = metrics(folder,arm)
            mem = receipt['memory']
            require(receipt['wall_s']>=record['curve'][-1]['train_s'] and
                    int((folder/'peak_kib').read_text())==mem['peak_kib']>0 and
                    mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                    mem['gpu_free_mib']>=14336 and not mem['util_pct'],'Unverified device or timing')
            fits[name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
                log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,
                **{k:v for k,v in record.items() if k!='curve'})
            for row in record['curve']:
                rows.append(dict(arm=arm,architecture=arm[0],mode='T',seed=seed,host=host,
                    **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                    checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
            print('TERMINAL',name,record['curve'][-1]['train_s'],receipt['wall_s'],receipt['final'])
    out = root/'results'
    out.mkdir()
    table = out/'p_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    keys = ('epochs','recipe','controls','bridge','score','nested','control','release','boundary','proof',
            'draw','uptake','hist','curation','graph')
    save(table.with_suffix('.json'),dict(scope='T24 S29 P terminal EMA; internal VALID only.',root=str(root),
        prepared=sha256(root/'prepared.json'),build=info,table_sha256=sha256(table),fits=fits,**{k:p[k] for k in keys}))
    print('SIGNED',sha256(table.with_suffix('.json')))


if __name__=='__main__':
    action,base,*args = sys.argv[1:]
    root = Path(base).resolve()
    if action=='prepare':
        prepare(root)
    else:
        {'fit':fit,'report':report}[action](root,*approved(root,*args))
