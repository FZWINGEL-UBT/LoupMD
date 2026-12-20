#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""T24 transfer of the nested P recipe: six new terminal EMAs vs signed C."""

import argparse
import json
from pathlib import Path

import mirap_development as m
from mirap_development import SEEDS, check_files, dev, million, require, rot
from mirap_horizon import MT24

NESTED = 'ebc94599940151e4210d18cc77258f1653fe469d41ea778eaea2fb75e1b4d9bc'
BRIDGE = 'cf25fab9f1f3761fe7f17fd188b4ee43b7dc4f6b4cd73180f7efbd625e9a7bb1'
P_RELEASE = '1c10e9fae67cb036cbacb5829ed4df9b593eeb38'
ARMS = ('BT','MT')
CELLS = ('B-C','S-C','B-P','S-P')
EFFECTS = {'B-P-B-C':(-1,0,1,0),'S-P-S-C':(0,-1,0,1),'S-C-B-C':(-1,1,0,0),
           'S-P-B-P':(0,0,-1,1),'interaction':(1,-1,-1,1)}


def controls(root,out):
    def load(study,sha):
        base = out.parent/f'{study}-e24'
        path = base/f'{study}_development_e24.json'
        million.require_hash(path,sha)
        return base,dev.load(path)
    rb,b = load('rotate',m.alt.E24_DEV)
    rm,s = load('mt',MT24)
    _,ct = load('ct',m.CT_DEV)
    require(s['training']['prior']==m.alt.E24_DEV and s['device']==b['device'] and
            s['panel']==b['panel']==dev.be.XYZ,'Different C panel or device')
    folders = {'BT':root.parent/'loup-f3r-rotate-e24','MT':root.parent/'loup-f3r-mt-e24'}
    prior = b['training']['training_report']
    _,_,baseline = rot.study(folders['BT'],24,prior)
    mirap = m.Mirap(folders['MT'],s['training']['training_report'],prior,ct)
    modes = {'BT':baseline,'MT':mirap}
    fits,archive = {},{}
    for a in ARMS:
        for seed in SEEDS:
            name = f'{a}-{seed}'
            signed = s['training']['fits'][name]
            million.require_hash(folders[a]/'runs'/name/'fit.json',signed['fit'])
            fit = fits[name] = dev.fit(folders[a],name,modes[a])
            require(fit[1]['final']==signed['final'],'C snapshot mismatch')
            row = s['points'][name]['24']
            if a=='BT':
                require(b['points'][name]['24']==row,'C reference score mismatch')
            archive[name,24] = rb if a=='BT' else rm,row
    return modes,fits,archive,s


class Transfer:
    angular = True
    legacy = False
    epochs = 24
    points = (24,)
    runs = tuple(f'{a}-{s}' for a in ARMS for s in SEEDS)

    def __init__(self,build,old,reader):
        self.engine,self.source = build['pin'],build['archive']
        require(self.engine==P_RELEASE,'Different P release')
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.count = {a:old[a].count[a] for a in ARMS}
        self.site_arms = tuple(a for a in ARMS if a in old[a].site_arms)
        self.metrics = reader


def paired(fits,name,record):
    work = ('epoch','updates','structures','atoms','draw','uid_fnv','slot_fnv','parent_fnv','low_fnv','tail_edges')
    # The V46 angular subset is derived from s1, not a counted work list.
    geometry = ('s1_edges','s2_edges')
    base = fits[name][2]['curve']
    other = fits['BT-'+name.split('-')[1]][2]['curve']
    rows = record['curve']
    require(len(rows)==24 and rows[-1]['updates']==98304 and rows[-1]['structures']==25165824,'P budget')
    for row,c,b in zip(rows,base,other,strict=True):
        require(all(row[k]==c[k]==b[k] for k in work) and all(row[k]==c[k] for k in geometry),
                (name,row['epoch'],'Different order, labels or geometry'))


def audit(root,out,old,training):
    import p_transfer as run
    modes,controls,_,_ = old
    path = root/'results/p_e24.json'
    ledger = run.g.checked(path,training)
    million.require_hash(path.with_suffix('.csv'),ledger['table_sha256'])
    prep,build,_ = run.approved(root,ledger['prepared'])
    nested = run.g.checked(out.parent/'nested-v1/ceiling_score.json',NESTED)
    bridge = run.g.checked(root.parent/'loup-f3r-t24-bridge/bridge.json',BRIDGE)
    require(bridge['passed'] and nested['transfer']['numeric_condition'] and
            ledger['nested']==nested['training'] and ledger['score']==NESTED and
            ledger['bridge']==BRIDGE and ledger['build']==build and ledger['epochs']==24 and
            ledger['recipe']=='P' and ledger['graph']==m.CENSUS and
            ledger['controls']=={a:run.CONTROLS[a][1] for a in ARMS},'Wrong P admission')
    check_files(root,{'census.json':m.CENSUS})
    require(all(prep[k]==ledger[k]==modes['MT'].ledger[k] for k in
                ('draw','hist','proof','boundary','release','curation','graph')),'Different T data')
    mode = Transfer(build,modes,run.metrics)
    require(set(ledger['fits'])==set(mode.runs),'Missing P fits')
    fits,hashes = {},{}
    for name in mode.runs:
        a = name.split('-')[0]
        item = ledger['fits'][name]
        folder = root/'runs'/name
        million.require_hash(folder/'fit.json',item['fit_sha256'])
        plan = dev.load(folder/'plan.json')
        require(item['plan']==plan==run.plan(root,prep,build,plan['host'],a) and
                item['command']==dev.load(folder/'command.json')==prep['commands'][name],
                'Wrong P device or command')
        fit = fits[name] = dev.fit(root,name,mode)
        _,receipt,record = fit
        require(receipt['final']==item['final'] and record['header']==item['header'] and
                item['initial']==receipt['files']['epoch-0.loupf']==controls[name][1]['files']['epoch-0.loupf'],
                'Changed P initial or final state')
        paired(controls,name,record)
        hashes[name] = dict(fit=item['fit_sha256'],initial=item['initial'],final=receipt['final'])
    return mode,fits,dict(training_report=training,prepared=ledger['prepared'],controls=ledger['controls'],
                          fits=hashes,bridge=BRIDGE,gate=NESTED,prior=MT24,build=build['pin'])


def score(root,out,old,p=None):
    modes,controls,archive,s = old
    data,devices = m.panels(root.parent),set()
    errors,heads,points = {},{},{}
    for arm,cell in zip(ARMS,CELLS[:2]):
        errors[cell],heads[cell] = [],[]
        for seed in SEEDS:
            name = f'{arm}-{seed}'
            row,err = m.read_point(out,name,24,controls[name],modes[arm],archive,data,devices)
            errors[cell].append(err)
            heads[cell].append(row['full'])
    require(devices=={tuple(s['device'])},'Changed historical device')
    if p is None:
        return m.summary(data,errors,heads,{'MT-BT':(-1,1)},SEEDS)
    mode,fits,signed = p
    for arm,cell in zip(ARMS,CELLS[2:]):
        errors[cell],heads[cell] = [],[]
        for seed in SEEDS:
            name = f'{arm}-{seed}'
            row,err = m.read_point(out,name,24,fits[name],mode,{},data,devices)
            errors[cell].append(err)
            heads[cell].append(row['full'])
            points[name] = {'24':row}
    require(devices=={tuple(s['device'])},'Changed P inference hardware or driver')
    return dict(training=signed,seeds=SEEDS,device=s['device'],panel=s['panel'],units=s['units'],points=points,
                terminal=m.summary(data,errors,heads,EFFECTS,SEEDS))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',required=True,help='Approved results/p_e24.json SHA256')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    old = controls(root,out)
    study = audit(root,out,old,args.training)
    path = out/'audit.json'
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,study[2])
        print(dev.sha256(path))
        return
    require(dev.load(path)==study[2],'Changed P admission')
    if args.stage=='predict':
        for name in study[0].runs:
            dev.predict(root,out,name,False,study[0])
        return
    result = score(root,out,old,study)
    path = out/'p_development_e24.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)),'Changed P score')
    print(dev.sha256(path))


if __name__=='__main__':
    main()
