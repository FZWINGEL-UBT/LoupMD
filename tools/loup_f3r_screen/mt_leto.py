#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One pre-score exception: MT-44 uses MT-43's physical device, not its seed or draw."""

import argparse
import csv
from pathlib import Path
import platform

import mt
from mt import g, r, require, save, sha256, sp

PREPARED = '988e15c98bc96bbd5653091e621321e19669f609a5607cde22973a1777ee6d00'
ATTEMPT = '03762ccf2441b946d78fd2503438429f086d7acbfccdc9222bd3ab4b089b31fd'
COMPLETED = {'MT-42':'8c341c9fa14b6a8b8b24380e8582729c7369bf33facae615352c41d5caa6549f',
             'MT-43':'a0a125580db191ed9900795f9ff9d1e5c2f7b5c14792e53f471fc838e845a5f5'}


def admission(root):
    p = g.checked(root/'prepared.json', PREPARED)
    require(sha256(Path(mt.__file__))==p['runner'], 'Changed MT runner')
    signed, manifest, old, refs, commands = mt.history(root)
    graph = mt.census(root, p['graph'], old, refs)
    info = g.checked(root/'build.json', p['build'])
    require(info==mt.package(root, info['pin'], info['sha256sums'], old) and p['commands']==commands and
            p['capacity']==graph['capacity'] and sha256(root/'frozen.json')==p['frozen'], 'Changed native release')
    archive = root/'attempts/leeloo-153826-yield75'
    index = archive/'sha256sums'
    require(sha256(index)==ATTEMPT and (archive/'leeloo.exit').read_text().strip()=='75' and
            not any((archive/'MT-44').glob('*.loupf')), 'Wrong interruption')
    for line in index.read_text().splitlines():
        digest, name = line.split()
        require(sha256(archive/name)==digest, 'Changed interrupted evidence')
    plans = {}
    for seed in (42,43,44):
        name = f'MT-{seed}'
        folder = (archive if seed==44 else root/'runs')/name
        if seed!=44:
            files = g.checked(folder/'fit.json', COMPLETED[name])['files']
            require(all(sha256(folder/k)==files[k] for k in ('plan.json','command.json','final.loupf')),
                    'Changed completed control')
        plans[seed] = sp.load(folder/'plan.json')
        cfg = plans[seed]
        ref = signed['fits'][f'RT-{seed}']['plan']
        require(cfg['prepared']==PREPARED and cfg['seed']==seed and cfg['host']==ref['host'] and
                cfg['gpu']==ref['gpu'] and cfg['runner']==p['runner'] and cfg['initial_G']==ref['initial_G'] and
                sp.load(folder/'command.json')==commands[name], 'Wrong original seed identity')
    original, device = plans[44], plans[43]
    before, after = (x['gpu'].split(', ') for x in (original,device))
    require(original['host']=='leeloo' and device['host']=='leto' and original['sm']==device['sm']==89 and
            before[0]==after[0] and before[1]!=after[1] and before[2:]==after[2:] and
            original['binaries']==device['binaries']==info['builds']['89']['binaries'], 'Not the paired Ada build')
    change = dict(seed=44, host=device['host'], gpu=device['gpu'], prior_host=original['host'],
                  prior_gpu=original['gpu'], runner=sha256(Path(__file__)), prepared=PREPARED, attempt=ATTEMPT,
                  completed=COMPLETED, timing='descriptive only', paired_clock_seeds=[42,43])
    return change, plans, p, manifest, refs, graph, info


def report(root, change, plans, p, refs, graph, info):
    rows,fits,budgets,matched = [],{},{},{}
    for seed,spec in plans.items():
        folder = root/'runs'/f'MT-{seed}'
        cmd = p['commands'][folder.name]
        receipt = sp.load(folder/'fit.json')
        files,mem = receipt['files'],receipt['memory']
        require(spec==sp.load(folder/'plan.json') and cmd==sp.load(folder/'command.json') and
                receipt['final']==files['final.loupf']==files['epoch-24.loupf'] and
                all(sha256(folder/k)==v for k,v in files.items()), 'Changed MT receipt')
        record = mt.read_record(folder, refs[seed]['CT'], graph, info['starts'][str(seed)])
        curves = dict(refs[seed], MT=record.pop('curve'))
        require(receipt['wall_s']>=curves['MT'][-1]['train_s']+record['normalization_s'] and
                mem['peak_kib']==int((folder/'peak_kib').read_text())>0 and
                mem['host_available_bytes']>=p['capacity']['min_available_gib']*sp.GIB and
                mem['gpu_free_mib']>=14336 and mem['util_pct']==0, 'Unverified time or resources')
        budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        matched[seed] = r.scale.matched(curves, budgets[seed])
        print('BUDGET',seed,budgets[seed],matched[seed], 'paired' if seed in change['paired_clock_seeds'] else change['timing'])
        fits[folder.name] = dict(plan=spec,command=cmd,fit_sha256=sha256(folder/'fit.json'),wall_s=receipt['wall_s'],
            log_sha256=files['train.log'],final=receipt['final'],initial=files['epoch-0.loupf'],memory=mem,**record)
        for row in curves['MT']:
            rows.append(dict(arm='MT',architecture='M',mode='T',seed=seed,host=spec['host'],
                **{k:v for k,v in row.items() if k!='valid'},**g.flattened(row['valid']),
                checkpoint_sha256=files[f"epoch-{row['epoch']}.loupf"]))
    out = root/'results'
    out.mkdir()
    table = out/'mt_e24.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(out/'mt_e24.json',dict(scope='MT vs RT/BT/CT. Internal VALID. Equal updates 42–44; paired clock 42/43 only.',
        root=str(root),build=info,prepared=PREPARED,relocation=change,table_sha256=sha256(table),fits=fits,
        matched_time=matched,budget_s=budgets,**{k:p[k] for k in ('epochs','backbone','prior','ct','graph',
            'control','release','boundary','proof','draw','uptake','hist','curation')}))
    print('SIGNED',sha256(out/'mt_e24.json'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','fit','report'])
    cli.add_argument('root',type=Path)
    cli.add_argument('relocation',nargs='?')
    args = cli.parse_args()
    root = args.root.resolve()
    change, plans, p, manifest, refs, graph, info = admission(root)
    path = root/'relocation.json'
    if args.action=='prepare':
        require(not path.exists() and not args.relocation, 'Relocation already sealed')
        sp.verify_data(root, manifest)
        save(path, change)
        print('RELOCATION',sha256(path))
        return
    require(args.relocation and g.checked(path,args.relocation)==change, 'Unapproved relocation')
    plans[44] = dict(plans[44],host=change['host'],gpu=change['gpu'],relocation=args.relocation)
    if args.action=='fit':
        require(platform.node().split('.')[0]==change['host'], 'Only the cleared MT-43 device')
        mt.fit(root/'runs/MT-44',p['commands']['MT-44'],plans[44],manifest,graph,info['starts']['44'],refs[44]['CT'])
    else:
        sp.verify_data(root, manifest)
        report(root,dict(change,sha256=args.relocation),plans,p,refs,graph,info)


if __name__=='__main__':
    main()
