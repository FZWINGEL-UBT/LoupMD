#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-S on the local T recipe. Signed historical controls; no selection or training."""

import argparse
import json
from pathlib import Path

import numpy as np

import alternative_development as alt
from alternative_development import dev, rot
from freeze import HEADS, MASKS, check_files, million, require
from rotate_effects import SEEDS, force

CT_DEV = '6f6882fd4afed34d3b0c8d1507660105b0fa97260aea249fc94b5ea515993391'
CENSUS = '298b3327eac04a2a8db6bfc16aff918afddbe220be3916ee01cde13564f22f03'
RELOCATION = 'c8b4a166d75287ed059b6dac4bd1ec259a6374c3327714b5a49d6b926612501f'
ARMS = ('BT','CT','RT','MT')
EFFECTS = {'MT-BT':(-1,0,0,1), 'MT-CT':(0,-1,0,1), 'MT-RT':(0,0,-1,1)}


def controls(root,out):
    """Use exactly the archived rows and their signed native readers, never refit."""
    rb,c = (root.parent/f'loup-f3r-{a}-e24' for a in ('rotate','ct'))
    archive = {}
    def history(arm,digest):
        folder = out.parent/f'{arm}-e24'
        path = folder/f'{arm}_development_e24.json'
        million.require_hash(path,digest)
        result = dev.load(path)
        for name,points in result['points'].items():
            if name.split('-')[0] not in alt.ARMS:
                continue
            for e,row in points.items():
                # CT reused R/B predictions already present in the rotation archive.
                known = archive.setdefault((name,int(e)),(folder,row))
                require(known[1]==row,'Historical prediction mismatch')
        return result
    prior = history('rotate',alt.E24_DEV)
    ct = history('ct',CT_DEV)
    ledger,_,old = rot.study(rb,24,prior['training']['training_report'])
    model = alt.Candidate(c,ct['training']['training_report'],prior['training'])
    signed,fits = alt.audit(c,rb,prior,old,model)
    require(dict(signed,training_report=ct['training']['training_report'])==ct['training'],
            'Historical training receipts changed')
    modes = {'BT':(rb,old), 'RT':(rb,old), 'CT':(c,model)}
    return prior['training']['training_report'],ledger,ct,modes,archive,fits


class Mirap:
    angular = True  # native per-SM builds; all post-descriptor joint flags are off
    legacy = False
    epochs = 24
    site_arms = ()
    runs = tuple(f'MT-{s}' for s in SEEDS)

    def __init__(self,root,training,prior,ct):
        import mt
        path = root/'results/mt_e24.json'
        million.require_hash(path,training)
        ledger = dev.load(path)
        million.require_hash(path.with_suffix('.csv'),ledger['table_sha256'])
        million.require_hash(root/'prepared.json',ledger['prepared'])
        p = dev.load(root/'prepared.json')
        require(p['runner']==dev.sha256(Path(mt.__file__)) and set(ledger['fits'])==set(self.runs) and
                p['epochs']==ledger['epochs']==24 and p['prior']==ledger['prior']==prior and
                p['ct']==ledger['ct']==ct['training']['training_report'] and p['graph']==ledger['graph']==CENSUS,
                'Wrong MT study, reader or references')
        check_files(root,{'build.json':p['build'],'frozen.json':p['frozen'],
                          'census.json':p['graph'],'rotate_draw.csv':p['draw']})
        build = dev.load(root/'build.json')
        require(build==ledger['build'],'Different MT build')
        self.engine,self.source = build['pin'],build['archive']
        million.require_hash(Path(build['package'])/'source.tar',self.source)
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.count,self.metrics = {'MT':mt.COUNT},mt.metrics
        self.model = mt.model
        self.prepared,self.ledger = p,ledger


def clocks(fits,arms):
    """Whole epochs only. Preserve the observed bracketing times, not an interpolation."""
    matched,budgets,endpoints = {},{},{}
    for seed in map(str,SEEDS):
        curves = {a:fits[f'{a}-{seed}'][2]['curve'] for a in arms}
        budget = budgets[seed] = min(c[-1]['train_s'] for c in curves.values())
        matched[seed] = {}
        for a,c in curves.items():
            name = f'{a}-{seed}'
            e = max((x['epoch'] for x in c if x['train_s']<=budget),default=0)
            require(e>0,f'No complete epoch at the common clock for {name}')
            matched[seed][a] = e
            t = c[e-1]['train_s']
            endpoints[name] = dict(epoch=e,train_s=t,fraction=t/budget,next_s=c[e]['train_s'] if e<24 else None,
                                   terminal_s=c[-1]['train_s'],wall_s=fits[name][1]['wall_s'])
    return dict(matched_time=matched,budget_s=budgets,endpoints=endpoints)


def relocation(root,refs):
    """The interrupted MT-44 attempt made no update. Only its replacement GPU changes."""
    path = root/'relocation.json'
    million.require_hash(path,RELOCATION)
    change = dev.load(path)
    check_files(root,{'prepared.json':change['prepared'],'tools/loup_f3r_screen/mt_leto.py':change['runner'],
                      'attempts/leeloo-153826-yield75/sha256sums':change['attempt'],
                      **{f'runs/{k}/fit.json':v for k,v in change['completed'].items()}})
    for n,prefix in ((43,''),(44,'prior_')):
        ref = refs['fits'][f'RT-{n}']['plan']
        require(all(change[prefix+k]==ref[k] for k in ('host','gpu')),'Device outside the signed relocation')
    return dict(change,sha256=RELOCATION)


def audit(root,training,refs,ct,mode,fits):
    p,ledger = mode.prepared,mode.ledger
    change = relocation(root,refs)
    require(ledger['relocation']==change,'Wrong seed-44 admission')
    require(all(p[k]==ledger[k]==refs[k] for k in ('draw','hist','proof','boundary','release','curation')),
            'MT TRAIN data or draw proof changed')
    graph = dev.load(root/'census.json')
    census = {(r['seed'],r['epoch']):r for r in graph['epochs']}
    require(graph['proof_sha256']==p['proof'] and len(census)==len(graph['epochs'])==72 and
            graph['eligible_frames']==4681912 and graph['eligible_atoms']==63427548,'Wrong MT census')
    hashes = ct['training']['fits'].copy()
    for s in SEEDS:
        name = f'MT-{s}'
        item,ref = ledger['fits'][name],refs['fits'][f'RT-{s}']
        folder = root/'runs'/name
        million.require_hash(folder/'fit.json',item['fit_sha256'])
        plan = dev.load(folder/'plan.json')
        command = dev.load(folder/'command.json')
        device = change if s==change['seed'] else ref['plan']
        require(plan==item['plan'] and plan['prepared']==ledger['prepared'] and
                plan.get('relocation')==(RELOCATION if s==change['seed'] else None) and
                all(plan[k]==device[k] for k in ('gpu','host')) and
                all(plan[k]==ref['plan'][k] for k in ('sm','initial_G','mode','epochs')) and
                all(plan[k]==p[k] for k in ('graph','runner','rotation','ct_runner','frozen','build')) and
                command==item['command']==p['commands'][name] and
                command[1:]==[*ref['command'][1:],'--mirap-s','1'], 'Different device, G or recipe')
        fit = fits[name] = dev.fit(root,name,mode)
        _,receipt,record = fit
        require(receipt['final']==item['final'] and receipt['files']['epoch-0.loupf']==item['initial'] and
                all(record[k]==item[k] for k in ('header','support_fnv','normalization_s')) and
                all(record['header'][k]==ref['header'][k] for k in ('e0_sha256','species')),
                'Wrong checkpoint, energy zeros or vocabulary')
        hashes[name] = dict(fit=item['fit_sha256'],final=receipt['final'],initial=item['initial'])
        # Wu et al., arXiv:2612.16718, Supp. S1: angular support is internal
        # to the 6 A list. Match examples and atoms, not V42's two edge counts.
        for i,row in enumerate(record['curve'],1):
            for a in alt.ARMS:
                old = fits[f'{a}-{s}'][2]['curve'][i-1]
                require(all(row[k]==old[k] for k in ('epoch','draw','uid_fnv','parent_fnv','slot_fnv','low_fnv',
                                                      'atoms','structures','updates','tail_edges')),'T exposure mismatch')
            require(row['s2_edges']==row['tail_edges']==0 and all(row[k]==census[s,i][k] for k in
                    ('atoms','s1_edges','s2_edges','angular_edges')), 'Different MT graph')
    timing = clocks(fits,ARMS)
    require(all(timing[k]==ledger[k] for k in ('budget_s','matched_time')),'Different four-way clock')
    for s,epochs in timing['matched_time'].items():
        name = f'MT-{s}'
        folder,receipt,record = fits[name]
        timing['endpoints'][name]['normalization_s'] = record['normalization_s']
        if epochs['MT']<24:
            ckpt = folder/f"epoch-{epochs['MT']}.loupf"
            million.require_hash(ckpt,receipt['files'][ckpt.name])
            header,_ = mode.model(ckpt,fits[f'RT-{s}'][0]/'epoch-0.loupf',False)
            require(header==record['header'],'Matched MT endpoint changed configuration or S12')
    return dict(training_report=training,prepared=ledger['prepared'],prior=alt.E24_DEV,ct=CT_DEV,
                fits=hashes,draw=p['draw'],graph=p['graph'],relocation=change,**timing)


def summary(data,errors,heads,effects,seeds):
    arms = tuple(errors)
    require(arms==tuple(heads) and all(len(heads[a])==len(seeds) for a in arms),'Unpaired head data')
    scores = {k:force(data[f[0]],(*f,'full'),errors,effects,seed_count=len(seeds)) for k,f in MASKS.items()}
    metrics = {}
    for h in HEADS:
        panel = data[h]
        scores[h] = force(panel,(h,'all','all','full'),errors,effects,seed_count=len(seeds))
        for field in 'ES':
            # Native E/S are already head RMSEs; no frame-level E/S in the signed controls.
            v = np.array([[r[h][field] for r in heads[a]] for a in arms])
            pool = np.sqrt(np.mean(v*v,axis=1))
            metrics[h+'_'+field] = dict(pooled=dict(zip(arms,pool)),per_seed=dict(zip(arms,v.tolist())),
                effects={k:dict(pooled=w@pool,per_seed=(w@v).tolist()) for k,w in effects.items()})
    return dict(seeds=seeds,force=scores,heads=metrics)


def read_point(out,name,e,fit,study,archive,data,devices):
    folder,expected = archive.get((name,e),(out,None))
    arm = name.split('-')[0]
    row,err = dev.read_point(folder,name,e,*fit,data,devices,study,zbl=3 if arm=='MT' else 2)
    text = (folder/name/str(e)/'efs.log').read_text().splitlines()
    require(f"[S1] ACE backbone={int(arm in ('BT','CT'))}" in text,'Wrong ACE backbone')
    if arm in ('CT','MT'):
        require(f"[S1] ACE high={int(arm=='CT')}" in text,'Wrong high branch')
    if arm=='MT':
        require('[S1] MIRAP-S=1' in text,'Inactive MIRAP-S')
    if expected is not None:
        require(row==expected,'Historical predictions changed')
    return row,err


def panels(cache):
    data = dev.panels(cache)
    for h,panel in data.items():
        counts = len(panel.rows),len(panel.frame),len(np.unique(panel.z))
        panel.masks[h,'all','all','full'] = np.ones(len(panel.frame),dtype=bool),counts
    return data


def score(root,out,ct,modes,archive,fits,signed):
    data = panels(root.parent)
    devices,points = set(),{}
    paired = signed['relocation']['paired_clock_seeds']
    errors = {p:{a:[] for a in ARMS} for p in (24,'matched')}
    heads = {p:{a:[] for a in ARMS} for p in errors}
    for a in ARMS:
        for s in SEEDS:
            name = f'{a}-{s}'
            points[name] = {}
            for e in rot.points(signed,name,24):
                row,err = read_point(out,name,e,fits[name],modes[a][1],archive,data,devices)
                points[name][str(e)] = row
                for stage,epoch in ((24,24),('matched',signed['matched_time'][str(s)][a])):
                    if e==epoch and (stage==24 or s in paired):
                        errors[stage][a].append(err)
                        heads[stage][a].append(row['full'])
    require(devices=={tuple(ct['device'])},'Different inference hardware or driver')
    return dict(training=signed,seeds=SEEDS,device=ct['device'],panel=dev.be.XYZ,units=ct['units'],points=points,
                engine=modes['MT'][1].engine,source=modes['MT'][1].source,
                terminal=summary(data,errors[24],heads[24],EFFECTS,SEEDS),
                common_time=summary(data,errors['matched'],heads['matched'],EFFECTS,paired))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',required=True,help='Approved results/mt_e24.json SHA256')
    cli.add_argument('--runs',nargs='+')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    prior,refs,ct,modes,archive,fits = controls(root,out)
    mode = Mirap(root,args.training,prior,ct)
    modes['MT'] = root,mode
    signed = audit(root,args.training,refs,ct,mode,fits)
    path = out/'audit.json'
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['matched_time'])
        return
    require(dev.load(path)==signed,'Changed MT admission')
    if args.stage=='predict':
        require(args.runs and set(args.runs)<=set(fits),'Unknown fit')
        for name in args.runs:
            folder,study = modes[name.split('-')[0]]
            study.points = [e for e in rot.points(signed,name,24) if (name,e) not in archive]
            if study.points:
                dev.predict(folder,out,name,False,study)
        return
    result = score(root,out,ct,modes,archive,fits,signed)
    path = out/'mt_development_e24.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)),'Changed MT comparison')
    print(dev.sha256(path))


if __name__=='__main__':
    main()
