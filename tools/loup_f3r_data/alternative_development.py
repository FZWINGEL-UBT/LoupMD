#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Independent CT-only E24 study. No refits or writes to the paired V42/V44 study."""

import argparse
import json
from pathlib import Path

import rotate_development as rot
from freeze import PLAN, check_files, million, require
from rotate_effects import SEEDS, analyze


dev = rot.dev
E24_DEV = '6166d369a4e7256813ad55fedab4982688f4d82dd81e3adc709b09f52d455460'
ARMS = ('RT','BT','CT')


def screen(terminal, common):
    """The signed numeric rule is directional vs RT, with an additional BT veto."""
    def delta(result,mask,control='RT'):
        return result[control]['force'][mask]['effects']['CT-'+control]['rmse'][0]
    against_r = terminal['RT']
    limits = PLAN['primary_delta_max_meV_A']
    margins = {k:bool(delta(terminal,k)<=v) for k,v in limits.items()}
    veto = []
    for k in ('general','rare'):
        effect = against_r['force'][k]['effects']['CT-RT']
        if effect['rmse'][2]>=0:
            veto.append(k+':unresolved')
        if sum(x[0]<0 for x in effect['per_seed'])<2:
            veto.append(k+':seed')
        if delta(common,k)>0:
            veto.append(k+':common_time')
        if against_r['retained'][k]['effects']['CT-RT']['rmse'][0]>0:
            veto.append(k+':retained')
    low = against_r['force']['low']['effects']['CT-RT']
    if sum(x[0]<=0 for x in low['per_seed'])<2:
        veto.append('low:seed')
    if low['mae'][0]>0:
        veto.append('low:MAE')
    for k in ('low','validation_low'):
        if delta(terminal,k)>0:
            veto.append(k+':RMSE')
    for key,v in against_r['heads'].items():
        if key[-1] in 'ES' and all(x>0 for x in v['effects']['CT-RT']['per_seed']):
            veto.append(key+':all_seeds')
    vs_b = [k for k in limits if delta(terminal,k,'BT')>0]
    return dict(margins=margins,low_strict=bool(delta(terminal,'low')<0),veto=veto,worse_than_BT=vs_b,
                numeric=bool(all(margins.values()) and not veto and not vs_b))


class Candidate:
    angular = True
    legacy = False
    epochs = 24
    count = {'CT':805819}
    site_arms = ('CT',)
    runs = tuple(f'CT-{s}' for s in SEEDS)

    def __init__(self,root,training,prior):
        import ct
        path = root/'results/ct_e24.json'
        million.require_hash(path,training)
        ledger = dev.load(path)
        million.require_hash(path.with_suffix('.csv'),ledger['table_sha256'])
        million.require_hash(root/'prepared.json',ledger['prepared'])
        p = dev.load(root/'prepared.json')
        require(p['runner']==dev.sha256(Path(ct.__file__)) and set(ledger['fits'])==set(self.runs) and
                p['epochs']==24 and ledger['prior']==p['prior']==prior['training_report'] and
                all(p[k]==prior[k] for k in ('draw','hist','proof','boundary')), 'Wrong CT or historical release')
        check_files(root,{'build.json':p['build'],'frozen.json':p['frozen'],'rotate_draw.csv':p['draw']})
        build = dev.load(root/'build.json')
        require(build==ledger['build'], 'Unmatched CT build')
        self.engine,self.source = build['pin'],build['archive']
        million.require_hash(Path(build['package'])/'source.tar',self.source)
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.metrics = ct.metrics
        self.ledger,self.prepared = ledger,p


def audit(root,reference,original,old,mode):
    fits,hashes,matched,budgets = {},{},{},{}
    for s in SEEDS:
        curves = {}
        for a in ARMS:
            name = f'{a}-{s}'
            if a=='CT':
                item = mode.ledger['fits'][name]
                folder = root/'runs'/name
                plan = dev.load(folder/'plan.json')
                require(plan==item['plan'] and plan['prepared']==mode.ledger['prepared'] and
                        plan['gpu']==original['training']['fits'][f'BT-{s}']['gpu'] and
                        dev.load(folder/'command.json')==mode.prepared['commands'][name]==item['command'],
                        'Wrong CT build, device or recipe')
                million.require_hash(folder/'fit.json',item['fit_sha256'])
                fit = dev.fit(root,name,mode)
                require(fit[1]['final']==item['final'] and fit[1]['files']['epoch-0.loupf']==item['initial'],
                        'Changed CT terminal or start')
            else:
                million.require_hash(reference/'runs'/name/'fit.json',original['training']['fits'][name]['fit'])
                fit = dev.fit(reference,name,old)
            fits[name] = fit
            hashes[name] = dict(fit=dev.sha256(fit[0]/'fit.json'),final=fit[1]['final'])
            curves[a] = fit[2]['curve']
        for c,b in zip(curves['CT'],curves['BT'],strict=True):
            require(all(c[k]==b[k] for k in ('draw','uid_fnv','parent_fnv','low_fnv','slot_fnv','atoms',
                                              's1_edges','s2_edges','structures','updates')), 'Not the same T draw')
        seconds = min(c[-1]['train_s'] for c in curves.values())
        budgets[str(s)] = seconds
        matched[str(s)] = {a:max(r['epoch'] for r in c if r['train_s']<=seconds) for a,c in curves.items()}
    require(mode.ledger['matched_time']==matched and mode.ledger['budget_s']==budgets, 'Wrong three-arm cut')
    return dict(prepared=mode.ledger['prepared'],prior=E24_DEV,fits=hashes,matched_time=matched,budget_s=budgets),fits


def sources(out, reference_out, prior, signed, name):
    archived = prior['points'].get(name,{})
    for e in rot.points(signed,name,24):
        yield e, reference_out if str(e) in archived else out


def score(root,out,reference_out,prior,old,mode,signed,fits):
    data = dev.panels(root.parent)
    groups = rot.scale.domains(root.parent,data,rot.scale.controls(root.parent)[2])
    require(groups==prior['groups'], 'DEV masks changed')
    devices,points = set(),{}
    errors = {p:{a:[] for a in ARMS} for p in (24,'matched')}
    heads = {p:{a:[] for a in ARMS} for p in errors}
    for name,fit in fits.items():
        a,seed = name.split('-')
        points[name] = {}
        for e,folder in sources(out,reference_out,prior,signed,name):
            if a=='CT':
                row,err = dev.read_point(folder,name,e,*fit,data,devices,mode)
                log = (folder/name/str(e)/'efs.log').read_text()
                require('[S1] ACE backbone=1' in log and '[S1] ACE high=1' in log,'Inactive V45 prediction')
            else:
                row,err = rot.read_point(folder,name,e,*fit,data,devices,old)
                if folder==reference_out:
                    require(row==prior['points'][name][str(e)],'Changed reference predictions')
            points[name][str(e)] = row
            for key,ep in ((24,24),('matched',signed['matched_time'][seed][a])):
                if e==ep:
                    errors[key][a].append(err)
                    heads[key][a].append(row['full'])
    require(len(devices)==1,'Different inference hardware or driver')
    def effects(stage):
        return {a:analyze(data,groups,{x:errors[stage][x] for x in (a,'CT')},
                          {x:heads[stage][x] for x in (a,'CT')},stage==24) for a in ('RT','BT')}
    terminal,common = effects(24),effects('matched')
    return dict(training=signed,engine=mode.engine,source=mode.source,reference_engine=old.engine,
                seeds=SEEDS,device=devices.pop(),points=points,units=prior['units'],panel=dev.be.XYZ,groups=groups,
                terminal=terminal,common_time=common,screen=screen(terminal,common))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',required=True,help='Approved results/ct_e24.json SHA256')
    cli.add_argument('--runs',nargs='+')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    reference,old_out = root.parent/'loup-f3r-rotate-e24',out.parent/'rotate-e24'
    prior_path = old_out/'rotate_development_e24.json'
    million.require_hash(prior_path,E24_DEV)
    prior = dev.load(prior_path)
    _,_,old = rot.study(reference,24,prior['training']['training_report'])
    mode = Candidate(root,args.training,prior['training'])
    path = out/'audit.json'
    if args.stage=='predict':
        signed = dev.load(path)
        require(signed['training_report']==args.training and signed['prior']==E24_DEV and args.runs and
                set(args.runs)<=set(signed['fits']), 'Unreleased fit')
        for name in args.runs:
            folder,study = (root,mode) if name.startswith('CT-') else (reference,old)
            study.points = [e for e,src in sources(out,old_out,prior,signed,name) if src==out]
            if study.points:
                million.require_hash(folder/'runs'/name/'fit.json',signed['fits'][name]['fit'])
                dev.predict(folder,out,name,False,study)
        return
    signed,fits = audit(root,reference,prior,old,mode)
    signed['training_report'] = args.training
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['matched_time'])
        return
    require(dev.load(path)==signed,'CT signatures changed')
    result = score(root,out,old_out,prior,old,mode,signed,fits)
    path = out/'ct_development_e24.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)), 'Changed CT comparison')
    print(result['screen'],dev.sha256(path))


if __name__=='__main__':
    main()
