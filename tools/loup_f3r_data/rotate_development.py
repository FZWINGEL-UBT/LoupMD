#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen parent-balanced E24 and conditional H72 DEV evaluator. Guard predict only."""

import argparse
import csv
import json
from pathlib import Path

import development as dev
import scale_development as scale
from freeze import check_files, million, require
from rotate_effects import ARMS, SEEDS, analyze, decisions

FAMILIES = (223844, 8090, 1073202, 169419, 1)
PROOF = 'e776976469976af3a42fbfeae012f2a54732255ec933a6aa4f91871747c2582a'
ROTATION = 'c452fdd243c3c8a7a89e182a4a86b2d296d940f1103c810d265804ec077b0071'
RELEASE = 'cf9e3c0c78883fbf68079a4d7107e57500901b1b7148a6bb4cc48c2d79e3c7a4'


def doses(path, epochs, prior):
    """Ordinary frames only. G rows and admitted additions have distinct denominators."""
    totals = {str(s):{m:{str(k):{'G':{},'add':{}} for k in range(1,6)} for m in 'FT'} for s in SEEDS}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if int(r['epoch'])!=epochs:
                continue
            bins = totals[r['seed']][r['mode']][r['k']][r['source']]
            v,n = r['visits'],int(r['frames'])
            require(v not in bins and n>0 and int(v)>=0, 'Invalid or duplicate dose bin')
            bins[v] = n
    for s,arms in totals.items():
        for mode,groups in arms.items():
            count = 0
            for k,parents in enumerate(FAMILIES,1):
                rows = groups[str(k)]
                g = 5 if k==5 else 1
                for src,num in (('G',g),('add',k-g)):
                    bins = rows[src]
                    require(sum(bins.values())==parents*num, 'Wrong multiplicity inventory')
                    if mode=='F' and src=='add':
                        require(all(int(v)==0 for v in bins), 'Addition in base arm')
                    else:
                        width = k if mode=='T' else g
                        expected = {divmod(n*epochs//24,width) for n in (7,8)}
                        require(all(any(q<=int(v)<=q+(r>0) for q,r in expected) for v in bins),
                                'Invalid rotation exposure')
                    count += sum(int(v)*n for v,n in bins.items())
            require(count==438439*epochs, 'Lost ordinary slots')
        require(all(arms['F'][k]==arms['T'][k] for k in ('1','5')), 'Changed G-only cohorts')
        if epochs==72:
            base = prior['doses'][s]['F']['3']['G']
            triplets = arms['T']['3']
            require(triplets['G']==base and triplets['add']=={v:2*n for v,n in base.items()},
                    'Triplet exposure does not reproduce E24 per-configuration visits')
    return totals


class Rotation:
    angular = True  # same native layout, binaries built separately for sm86 and sm89
    legacy = False

    def __init__(self, root, ledger, prepared, epochs, arms):
        import rotate
        import rotate_preflight
        self.epochs = epochs
        self.arms = self.site_arms = arms
        self.runs = tuple(f'{a}-{s}' for s in SEEDS for a in self.arms)
        self.metrics = rotate.metrics
        self.count = {a:rotate.WIDTH[a[0]] for a in self.arms}
        build = dev.load(root/'build.json')
        self.engine, self.source = build['pin'],build['archive']
        million.require_hash(Path(build['package'])/'source.tar',self.source)
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        require(ledger['build']==build and prepared['runner']==dev.sha256(Path(rotate.__file__)) and
                prepared['preflight']==dev.sha256(Path(rotate_preflight.__file__)), 'Changed build or native reader')


def study(root, epochs, digest, prior=None):
    path = root/f'results/rotate_e{epochs}.json'
    million.require_hash(path,digest)
    ledger = dev.load(path)
    million.require_hash(path.with_suffix('.csv'),ledger['table_sha256'])
    million.require_hash(root/'prepared.json',ledger['prepared'])
    p = dev.load(root/'prepared.json')
    require(p['epochs']==epochs and p['release']==RELEASE and p['proof']==ROTATION and
            p['primary_audit']==PROOF and all(ledger[k]==p[k] for k in
            ('epochs','backbone','prior','control','release','boundary','proof','draw','uptake','hist','curation')),
            'Different experiment')
    if prior:
        require(p['prior']==prior['training']['training_report'] and
                all(p[k]==prior['training'][k] for k in ('draw','hist','proof','boundary')), 'Different H72 prefix')
    check_files(root,{'build.json':p['build'],'frozen.json':p['frozen'],'rotate_draw.csv':p['draw'],
                      'rotate_hist.csv':p['hist']})
    check_files(root.parent,{'loup-f3r-rotate-proof/proof.json':ROTATION,
                             'loup-f3r-rotate-audit-v1/audit.json':p['boundary']})
    arms = ARMS if epochs==24 else tuple(prior['screen']['diagnostic']+m for m in 'FT')
    require(set(ledger['fits'])=={f'{a}-{s}' for s in SEEDS for a in arms}, 'Missing cell or different backbone')
    mode = Rotation(root,ledger,p,epochs,arms)
    return ledger,p,mode


def draw_proof(path, epochs):
    with path.open(newline='') as f:
        rows = {(r['seed'],r['mode'],int(r['epoch'])):r for r in csv.DictReader(f)}
    # The first visit is canonical G. All slots therefore agree for the first
    # three epochs. Only siblings may differ, not parent or mandatory order.
    slots = ('parent_fnv','low_fnv','slot_fnv')
    for s in map(str,SEEDS):
        for e in range(1,epochs+1):
            first = rows[s,'F',1+(e-1)%24]
            for arm in 'FT':
                r = rows[s,arm,e]
                require(all(r[k]==first[k] for k in slots), 'Unmatched parent, replay or mandatory slot')
            f,t = rows[s,'F',e],rows[s,'T',e]
            require(all((f[k]==t[k])==(e<=3) for k in ('draw','uid_fnv')), 'Incorrect first rotation')
    return rows


def matches(root, epochs, ledger, p, mode, old):
    fits, signatures, budgets, matched = {},{},{},{}
    draws = draw_proof(root/'rotate_draw.csv',epochs)
    for seed in SEEDS:
        curves = {}
        for arm in mode.arms:
            name = f'{arm}-{seed}'
            item = ledger['fits'][name]
            folder = root/'runs'/name
            million.require_hash(folder/'fit.json',item['fit_sha256'])
            plan = dev.load(folder/'plan.json')
            require(plan==item['plan'] and plan['prepared']==ledger['prepared'] and
                    (plan['architecture'],plan['mode'],plan['epochs'])==(arm[0],arm[1],epochs) and
                    all(plan[k]==p[k] for k in ('runner','preflight','release','boundary','proof','curation','frozen','build')) and
                    dev.load(folder/'command.json')==p['commands'][name]==item['command'], 'Different training plan')
            fit = dev.fit(root,name,mode)
            _, receipt, record = fit
            require(receipt['final']==item['final'] and receipt['files']['epoch-0.loupf']==item['initial'] and
                    receipt['files']['train.log']==item['log_sha256'], 'Different terminal, start or training log')
            if old:
                anchor = old['training']['fits'][name]
                require(anchor['initial']==item['initial'] and anchor['gpu']==plan['gpu'], 'Changed E24 start/device')
            signatures[name] = dict(fit=item['fit_sha256'],initial=item['initial'],final=item['final'],gpu=plan['gpu'])
            fits[name] = fit
            curves[arm] = record['curve']
        first = mode.arms[0]
        ref = signatures[f'{first}-{seed}']['gpu']
        require(all(signatures[f'{a}-{seed}']['gpu']==ref for a in mode.arms), 'Mixed training devices within seed')
        for a in mode.arms:
            for i,r in enumerate(curves[a]):
                target = draws[str(seed),a[1],i+1]
                require(all(r[k]==target[k] for k in ('draw','uid_fnv','parent_fnv','slot_fnv','low_fnv')) and
                        r['atoms']==int(target['atoms']) and r['s1_edges']==r['s2_edges']==int(target['edges']),
                        'Unmatched architecture draws')
        seconds = min(c[-1]['train_s'] for c in curves.values())
        budgets[str(seed)] = seconds
        matched[str(seed)] = {a:max(r['epoch'] for r in c if r['train_s']<=seconds) for a,c in curves.items()}
    require(budgets==ledger['budget_s'] and matched==ledger['matched_time'], 'Different common clock')
    return dict(prepared=ledger['prepared'],matched_time=matched,budget_s=budgets,fits=signatures,
                **{k:p[k] for k in ('draw','hist','proof','boundary','build')}),fits


def points(signed, name, epochs):
    arm,seed = name.split('-')
    return sorted({epochs,signed['matched_time'][seed][arm]})


def read_point(out, name, e, fit, data, devices, mode):
    row,err = dev.read_point(out,name,e,*fit,data,devices,mode)
    log = (out/name/str(e)/'efs.log').read_text()
    require(f"[S1] ACE backbone={int(name[0]=='B')}" in log, 'Wrong ACE inference branch')
    return row,err


def score(root,out,mode,signed,fits,g,prior):
    data = dev.panels(root.parent)
    groups = scale.domains(root.parent,data,g)
    devices,rows = set(),{}
    final,heads,timed,at_time = {},{},{},{}
    if prior:
        prev,old_out,old_mode = prior
        old_root = root.parent/'loup-f3r-rotate-e24'
        require(groups==prev['groups'] and prev['engine']==mode.engine and prev['source']==mode.source,
                'Different E24 build or masks')
        for a in mode.arms:
            key = a+'24'
            final[key],heads[key] = [],[]
            for seed in SEEDS:
                name = f'{a}-{seed}'
                fit = dev.fit(old_root,name,old_mode)
                million.require_hash(fit[0]/'fit.json',prev['training']['fits'][name]['fit'])
                row,err = read_point(old_out,name,24,fit,data,devices,old_mode)
                require(row==prev['points'][name]['24'], 'E24 reference predictions changed')
                final[key].append(err)
                heads[key].append(row['full'])
    for a in (mode.arms if prior else ARMS):
        key = a+'72' if prior else a
        final[key],heads[key],timed[key],at_time[key] = [],[],[],[]
        for seed in SEEDS:
            name = f'{a}-{seed}'
            rows[name] = {}
            for e in points(signed,name,mode.epochs):
                row,err = read_point(out,name,e,fits[name],data,devices,mode)
                rows[name][str(e)] = row
                if e==mode.epochs:
                    final[key].append(err)
                    heads[key].append(row['full'])
                if e==signed['matched_time'][str(seed)][a]:
                    timed[key].append(err)
                    at_time[key].append(row['full'])
    require(len(devices)==1,'Mixed prediction devices')
    terminal = analyze(data,groups,final,heads)
    clock = analyze(data,groups,timed,at_time,False)
    result = dict(training=signed,engine=mode.engine,source=mode.source,device=devices.pop(),seeds=SEEDS,
                  panel=dev.be.XYZ,groups=groups,points=rows,terminal=terminal,common_time=clock,
                  doses=doses(root/'rotate_hist.csv',mode.epochs,prior[0] if prior else None),
                  units=dict(force='meV/A',energy='meV/atom',stress='meV/A^3',force_order=['RMSE','MAE'],
                             intervals=['pooled','formula_p025','formula_p975']))
    if not prior:
        result['screen'] = decisions(terminal,clock)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',required=True,help='Approved results/rotate_e{24,72}.json SHA256')
    cli.add_argument('--e24',help='Approved E24 DEV digest; required only for H72')
    cli.add_argument('--runs',nargs='+')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    epochs = 72 if args.e24 else 24
    require(root.name==f'loup-f3r-rotate-e{epochs}', 'Wrong horizon')
    g = scale.controls(root.parent)[2]
    check_files(root.parent,{'loup-f3r-scale-v1/manifest.json':RELEASE,'loup-f3r-scale-audit-v1/audit.json':PROOF})
    old = prior = None
    if args.e24:
        old_out = out.parent/'rotate-e24'
        path = old_out/'rotate_development_e24.json'
        million.require_hash(path,args.e24)
        old = dev.load(path)
    ledger,p,mode = study(root,epochs,args.training,old)
    require(p['curation']==g['training']['curation'] and ledger['control']==g['training_report'], 'Changed G')
    path = out/'audit.json'
    if args.stage=='predict':
        signed = dev.load(path)
        require(args.runs and set(args.runs)<=set(mode.runs) and
                signed['training_report']==args.training and signed['e24']==args.e24,'Different signed study')
        for name in args.runs:
            million.require_hash(root/'runs'/name/'fit.json',signed['fits'][name]['fit'])
            mode.points = points(signed,name,epochs)
            dev.predict(root,out,name,False,mode)
        return
    signed,fits = matches(root,epochs,ledger,p,mode,old)
    signed.update(training_report=args.training,e24=args.e24)
    if args.stage=='audit':
        doses(root/'rotate_hist.csv',epochs,old)
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['matched_time'])
        return
    require(dev.load(path)==signed,'Changed rotation receipt')
    if args.e24:
        _,_,old_mode = study(root.parent/'loup-f3r-rotate-e24',24,old['training']['training_report'])
        prior = old,old_out,old_mode
    result = score(root,out,mode,signed,fits,g,prior)
    path = out/f'rotate_development_e{epochs}.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)), 'Changed paired DEV scores')
    print(result.get('screen'),dev.sha256(path))


if __name__=='__main__':
    main()
