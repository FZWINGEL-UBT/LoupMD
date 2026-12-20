#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Fresh legacy MIRAP-S H72 on the signed BT rotation, never an E24 continuation."""

import argparse
import csv
import math
from pathlib import Path
import platform
import re
import subprocess
import time

import mt
import mt_leto
from mt import HEADS, digests, fields, g, pre, r, require, save, sha256, sp

PREVIOUS = '98ad127eaf5490a487b411ec54611456c0de78321f14c9eba59ef510be0c8b23'
PRIOR = 'd8ccabe99587733bafa4ed5e77a774c88839d50b279fb3845209499d2b90753b'
SEEDS = (42,43,44)
# Only an explicitly cleared 44 fallback; an eligible device is not an authorization.
MURPHY = 'NVIDIA RTX 4000 Ada Generation, GPU-c0a0b842-7060-5160-d80b-a5972b8c267a, 595.99.02, 8.9'
WORK = ('epoch','atoms','draw','uid_fnv','parent_fnv','low_fnv','slot_fnv')
GEOMETRY = ('s1_edges','s2_edges','angular_edges','radial_fp32','angular_fp32')


def controls(root):
    require(root.name=='loup-f3r-mt-e72', 'Use a new H72 root')
    short = root.parent/'loup-f3r-mt-e24'
    prior = root.parent/'loup-f3r-rotate-e72'
    m = g.checked(short/'results/mt_e24.json', PREVIOUS)
    b = g.checked(prior/'results/rotate_e72.json', PRIOR)
    require(m['table_sha256']==sha256(short/'results/mt_e24.csv') and b['table_sha256']==sha256(prior/'results/rotate_e72.csv')
            and sha256(Path(mt.__file__))==m['fits']['MT-42']['plan']['runner'] and
            sha256(Path(mt_leto.__file__))==m['relocation']['runner'], 'Changed historical readers or clocks')
    change, _, _, manifest, refs, graph24, info = mt_leto.admission(short)
    _, manifest72, _, old = pre.approved(prior, b['prepared'])
    require(m['relocation']==dict(change,sha256=sha256(short/'relocation.json')) and
            manifest==manifest72 and m['build']==info==mt.package(root,info['pin'],info['sha256sums'],old) and
            m['graph']==mt.GRAPH and m['proof']==b['proof']==old['proof'] and
            (root/'rotate_draw.csv').samefile(prior/'rotate_draw.csv'), 'Unmatched historical proof or native build')
    curves, commands, devices = {}, {}, {}
    for seed in SEEDS:
        name = f'MT-{seed}'
        item = m['fits'][name]
        folder = short/'runs'/name
        receipt = g.checked(folder/'fit.json',item['fit_sha256'])
        require(all(sha256(folder/k)==receipt['files'][k] for k in ('plan.json','command.json','train.log',
                'epoch-0.loupf','epoch-24.loupf','final.loupf')) and
                item['plan']==sp.load(folder/'plan.json') and item['command']==sp.load(folder/'command.json') and
                item['initial']==receipt['files']['epoch-0.loupf'] and item['final']==receipt['files']['epoch-24.loupf'],
                'Changed historical MT fit')
        earlier = mt.read_record(folder,refs[seed]['CT'],graph24,info['starts'][str(seed)])
        early_curve = earlier.pop('curve')
        require(all(item[k]==v for k,v in earlier.items()), 'MT24 regression mismatch')
        base = b['fits'][f'BT-{seed}']
        folder = prior/'runs'/f'BT-{seed}'
        files = g.checked(folder/'fit.json',base['fit_sha256'])['files']
        require(all(sha256(folder/k)==files[k] for k in ('plan.json','command.json','train.log','epoch-0.loupf',
                'epoch-72.loupf','final.loupf')) and base['plan']==sp.load(folder/'plan.json') and
                base['command']==sp.load(folder/'command.json')==old['commands'][folder.name], 'Changed BT72')
        curve = r.metrics(folder,'BT')['curve']
        require(all(x[k]==y[k] for x,y in zip(curve[:24],early_curve,strict=True) for k in WORK), 'Different E24 prefix')
        curves[seed] = curve
        cmd = item['command'].copy()
        cmd[0] = str(root/Path(cmd[0]).relative_to(short))
        cmd[cmd.index('--epochs')+1] = '72'
        require(cmd[1:-2]==base['command'][1:-2] and cmd[-2:]==['--mirap-s','1'] and
                base['command'][-2:]==['--ace-backbone','1'] and Path(cmd[0]).samefile(item['command'][0]),
                'Different T recipe')
        commands[name] = cmd
        spec = base['plan']
        devices[str(seed)] = {spec['host']:spec['gpu']}
    devices['44']['murphy'] = MURPHY
    return old, m, b, manifest, curves, commands, devices, graph24


def admission(root, digest):
    old,m,b,manifest,curves,commands,devices,short = controls(root)
    graph = g.checked(root/'census.json',digest)
    cap = graph['capacity']
    require(graph['horizon']==72 and len(graph['epochs'])==216 and graph['previous_census_sha256']==mt.GRAPH and
            graph['prior_fit_sha256']==PRIOR and graph['mt_e24_sha256']==PREVIOUS and
            graph['mt_e24_table_sha256']==m['table_sha256'] and graph['bt_e72_table_sha256']==b['table_sha256'] and
            all(graph['native'][k]==m['build'][k] for k in ('pin','archive','sha256sums','headers','qa')) and
            all(graph[k]==short[k] for k in ('proof_sha256','rotation_audit_sha256','release_sha256','eligible_atoms',
                'eligible_frames','eligible_fnv','eligible_sha256','train_frames','train_atoms','force','s12')) and
            cap['min_available_gib']>=145 and cap['min_available_gib']*sp.GIB>cap['host_bytes']>0 and
            0<cap['variable_device_bound_bytes']+cap['optimizer_allowance_bytes']<14336*2**20, 'Bad H72 census')
    for seed,curve in curves.items():
        table = [x for x in graph['epochs'] if x['seed']==seed]
        initial = graph['previous_starts'][str(seed)]
        start = m['fits'][f'MT-{seed}']
        require(initial['initial']==start['initial'] and initial['s12_sha256']==start['header']['s12_sha256'],
                'Wrong approved S12 reference')
        for x,y in zip(table[:24],(v for v in short['epochs'] if v['seed']==seed),strict=True):
            require(all(x[k]==y[k] for k in (*WORK,*GEOMETRY,'edges','unique_frames')), 'H72 census prefix drift')
        for row,ref in zip(table,curve,strict=True):
            require(all(row[k]==ref[k] for k in WORK) and row['s2_edges']==0 and
                    row['angular_edges']<row['edges']==ref['s1_edges']<row['s1_edges'], 'Changed geometry or dose')
    frozen = g.checked(Path(b['root'])/'frozen.json', old['frozen'])
    frozen.update(backbone='M',orders={host:['MT'] for host in mt.STATIONS},eligible=devices)
    p = dict(old, backbone='M', prior=PRIOR, previous=PREVIOUS, graph=digest, commands=commands, capacity=cap,
             rotation=old['runner'], runner=sha256(Path(__file__)), mt_runner=sha256(Path(mt.__file__)),
             devices=devices, starts={k:v['initial'] for k,v in m['fits'].items()})
    stamp = r.stamps(root,manifest)
    sp.verify_data(root,manifest)
    require(stamp==r.stamps(root,manifest), 'M5 changed during admission')
    # st_dev is mount-local; pin the shared paths, NFS inode, size, ctime and mtime.
    p['inputs'] = portable(stamp)
    return p, m['build'], frozen, manifest, curves


def portable(stamp):
    return {path:[row[0],*row[2:]] for path,row in stamp.items()}


def plan(root,p,seed,host):
    name = f'MT-{seed}'
    base = g.checked(root.parent/'loup-f3r-rotate-e72/results/rotate_e72.json',PRIOR)['fits'][f'BT-{seed}']['plan']
    info = g.checked(root/'build.json',p['build'])
    gpu = p['devices'][str(seed)][host]
    return dict(base, host=host, gpu=gpu, paired_clock=(gpu==base['gpu']), md=info['pin'], source=info['archive'],
                binaries=info['builds'][str(base['sm'])]['binaries'], architecture='M', arm='MT',
                prepared=sha256(root/'prepared.json'), start=p['starts'][name], **{k:p[k] for k in
                ('prior','previous','graph','runner','rotation','mt_runner','frozen','build')})


def metrics(folder,arm):
    root = folder.parents[1]
    spec = sp.load(folder/'plan.json')
    seed = spec['seed']
    require(arm==spec['arm']=='MT' and folder.name==f'MT-{seed}' and spec['previous']==PREVIOUS and
            spec['prior']==PRIOR and spec['epochs']==72, 'Wrong study or seed')
    graph = g.checked(root/'census.json',spec['graph'])
    short = g.checked(root.parent/'loup-f3r-mt-e24/results/mt_e24.json',PREVIOUS)['fits'][folder.name]
    anchor = r.anchor(root,seed)
    initial = graph['previous_starts'][str(seed)]
    require(sha256(anchor)==spec['initial_G'] and sha256(folder/'epoch-0.loupf')==spec['start']==short['initial']
            ==initial['initial'] and initial['s12_sha256']==short['header']['s12_sha256'],
            'Not the exact MT24 scratch start')
    header, terminal = mt.model(folder/'final.loupf',anchor,False)
    init = short['init']
    require(header==short['header'] and all(init[k][i]!=terminal[k][i] for k in mt.BLOCKS for i in range(2)),
            'Changed S12 or inactive terminal parameters')
    text = (folder/'train.log').read_text()
    require(all(token in text for token in (g.BALANCE, f'Loaded checkpoint {anchor} ', '[S1] MIRAP-S=1',
        f'params={mt.COUNT} | train=5000000 valid=1024 test=0','[SOAP] centered projected variance',
        '[Loss] force_sites=12 force_huber_RMS_eV_A=0','[Checkpoint] Saved final.loupf [OK]',
        '[Budget] pair_context=0 message_pass=0 epoch_samples=1048576 updates=294912',
        '[Parent] mode=rotate anchor=1474560 parents=1474556 eligible=4137311 excluded=318088 period=24')),
        'Changed H72 recipe')
    norm, = fields(text,'MIRAP')
    seconds = float(norm['normalization_s'])
    require(0<seconds<math.inf and norm['hash']==graph['eligible_fnv']==short['support_fnv'] and
            int(norm['frames'])==graph['eligible_frames'] and int(norm['atoms'])==graph['eligible_atoms'], 'Wrong S12')
    require([(int(s['epoch']),int(s['updates']),s['path']) for s in fields(text,'Snapshot')]==
            [(i,g.train.UPDATES*i,f'epoch-{i}.loupf') for i in range(73)], 'Wrong MT72 snapshots')
    valid = re.findall(r'Valid Head\[(\w+)\]: E=(\S+) meV/at\s+F=(\S+) meV/A\s+S=(\S+) meV/A\^3 \(nE=(\d+)\)',text)
    require([(v[0],v[4]) for v in valid]==[(h,'512') for h in HEADS]*73 and
            all(0<=float(x)<math.inf for v in valid for x in v[1:4]), 'Missing or nonfinite TRAIN monitor')
    def heads(i):
        return {v[0]:dict(zip('EFS',map(float,v[1:4]))) for v in valid[2*i:2*i+2]}
    geom = (v for v in graph['epochs'] if v['seed']==seed)
    losses = re.findall(r'\[Epoch\s+(\d+)\] loss=(\S+)',text)
    curve = []
    for i,ref,w,d,parent,(ep,loss) in zip(range(1,73),geom,fields(text,'Work'),fields(text,'Draw'),
                                          fields(text,'ParentDraw'),losses,strict=True):
        clock = float(w['train_s'])
        expected = dict(updates=i*g.train.UPDATES,structures=i*g.train.DRAW,tail_edges=0,
                        **{k:ref[k] for k in (*WORK,*GEOMETRY)})
        require(i==int(ep)==int(d['epoch'])==int(parent['epoch'])==ref['epoch'] and
                d['hash']==ref['draw'] and parent['parent']==ref['parent_fnv'] and
                all(int(w[k])==expected[k] for k in g.train.WORK) and 0<=float(loss)<math.inf and
                (curve[-1]['train_s'] if curve else 0)<clock<math.inf, f'MT72 dose or clock mismatch E{i}')
        curve.append(dict(expected, loss=float(loss), train_s=clock, valid=heads(i)))
    return dict(header=header,init=init,terminal=terminal,normalization_s=seconds,support_fnv=norm['hash'],
                initial_valid=heads(0),curve=curve)


def fit(root, p, seed):
    host = platform.node().split('.')[0]
    spec = plan(root,p,seed,host)
    folder = root/'pending'/f'MT-{seed}'
    target = root/'runs'/folder.name
    cmd = p['commands'][folder.name]
    manifest = g.checked(root.parent/sp.RELEASE/'manifest.json',p['release'])
    stamp = r.stamps(root,manifest)
    require(not target.exists() and portable(stamp)==p['inputs'] and
            sha256(Path(cmd[0]))==spec['binaries']['loup_f_train'] and sha256(r.anchor(root,seed))==spec['initial_G'] and
            sha256(Path(mt.__file__))==p['mt_runner'] and sha256(root/'census.json')==p['graph'], 'Changed admission')
    memory = r.scale.hardware(spec,p['capacity'])
    if memory['util_pct'] or subprocess.check_output(
            ['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
        raise SystemExit(75)
    folder.mkdir()
    save(folder/'plan.json',spec)
    save(folder/'command.json',cmd)
    print('LAUNCH',host,folder,flush=True)
    begin = time.perf_counter()
    with (folder/'train.log').open('xb') as out, (folder/'train.stderr').open('xb') as err:
        subprocess.run(['/usr/bin/time','-f','%M','-o','peak_kib','stdbuf','-oL',*cmd],cwd=folder,
                       stdout=out,stderr=err,check=True)
    wall = time.perf_counter()-begin
    require(stamp==r.stamps(root,manifest), 'TRAIN changed during fit')
    record = metrics(folder,'MT')
    files = digests(folder)
    require(all(f'epoch-{i}.loupf' in files for i in range(73)) and
            files['epoch-72.loupf']==files['final.loupf'], 'Missing snapshot or terminal mismatch')
    memory['peak_kib'] = int((folder/'peak_kib').read_text())
    save(folder/'fit.json',dict(wall_s=wall,files=files,final=files['final.loupf'],memory=memory,inputs=stamp))
    folder.rename(target)
    print('READY',target,files['final.loupf'],wall,record['curve'][-1]['train_s'],flush=True)


def report(root,p,info,curves):
    rows,fits,budgets,matched,paired = [],{},{},{},[]
    for seed in SEEDS:
        folder = root/'runs'/f'MT-{seed}'
        spec,cmd,receipt = [sp.load(folder/f'{x}.json') for x in ('plan','command','fit')]
        files,mem = receipt['files'],receipt['memory']
        require(spec==plan(root,p,seed,spec['host']) and cmd==p['commands'][folder.name] and
                portable(receipt['inputs'])==p['inputs'] and receipt['final']==files['final.loupf']==files['epoch-72.loupf']
                and all(sha256(folder/k)==v for k,v in files.items()), 'Changed MT72 proof')
        record = metrics(folder,'MT')
        pair = dict(BT=curves[seed],MT=record.pop('curve'))
        require(receipt['wall_s']>=pair['MT'][-1]['train_s']+record['normalization_s'] and
                mem['peak_kib']==int((folder/'peak_kib').read_text())>0 and
                mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                mem['gpu_free_mib']>=14336 and mem['util_pct']==0, 'Unverified time or resources')
        if spec['paired_clock']:
            paired.append(seed)
        budgets[seed] = min(c[-1]['train_s'] for c in pair.values())
        matched[seed] = r.scale.matched(pair,budgets[seed])
        print('BUDGET',seed,budgets[seed],matched[seed],spec['paired_clock'])
        fits[folder.name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
            log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,**record)
        for row in pair['MT']:
            rows.append(dict(arm='MT',architecture='M',mode='T',seed=seed,host=spec['host'],
                **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
    out = root/'results'
    out.mkdir()
    table = out/'mt_e72.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(table.with_suffix('.json'),dict(scope='Fresh MT H72 vs archived BT H72. Internal VALID only.',
        root=str(root),build=info,prepared=sha256(root/'prepared.json'),paired_clock_seeds=paired,
        table_sha256=sha256(table),fits=fits,matched_time=matched,budget_s=budgets,
        **{k:p[k] for k in ('epochs','backbone','prior','previous','graph','control','release','boundary','proof',
                            'draw','uptake','hist','curation')}))
    print('SIGNED',sha256(table.with_suffix('.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    for action in ('prepare','fit','report'):
        parser = sub.add_parser(action)
        parser.add_argument('root',type=Path)
        parser.add_argument('graph' if action=='prepare' else 'prepared')
        if action=='fit':
            parser.add_argument('seed',type=int,choices=SEEDS)
    args = cli.parse_args()
    root = args.root.resolve()
    if args.action=='prepare':
        p,info,frozen,_,_ = admission(root,args.graph)
        save(root/'build.json',info)
        save(root/'frozen.json',frozen)
        save(root/'prepared.json',dict(p,build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json')))
        print('PREPARED',sha256(root/'prepared.json'))
        return
    p = g.checked(root/'prepared.json',args.prepared)
    require(p['runner']==sha256(Path(__file__)) and p['prior']==PRIOR and p['previous']==PREVIOUS,
            'Wrong signed horizon')
    if args.action=='fit':
        fit(root,p,args.seed)
        return
    meta,info,frozen,_,curves = admission(root,p['graph'])
    require(p==dict(meta,build=sha256(root/'build.json'),frozen=sha256(root/'frozen.json')) and
            info==sp.load(root/'build.json') and frozen==sp.load(root/'frozen.json'), 'Changed H72 release')
    report(root,p,info,curves)


if __name__=='__main__':
    main()
