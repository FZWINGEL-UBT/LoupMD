#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-M on T24, recipe C only. Score one EMA per fit, not a selection curve."""

import argparse
import json
from pathlib import Path

import numpy as np

import p_development as prior
from mirap_development import SEEDS, dev, million, panels, read_point, require, summary

PIN = '3d548451a94f33ac45ee67874d8cc16ebf0770e9'
SOURCE = '0ba9cf0329e8554ad4ac450f7da00b6a4adef317e12425be5d887727059c01a0'
NESTED = '309dd5a8b1f68147b8faf78fd0a21f70b4c0ab7613607599a5dc7dbebe246f08'
ADMISSION = 'dfdda3e5f081e88365bcb1c3f3b2bb2146a256a06d806689b5d91e02dec0e097'
EFFECTS = {'M-S':(0,-1,1),'M-B':(-1,0,1),'S-B':(-1,1,0)}


class Medium:
    angular = True
    legacy = False
    epochs = 24
    points = (24,)
    runs = tuple(f'MED-{s}' for s in SEEDS)
    site_arms = ()
    engine,source = PIN,SOURCE

    def __init__(self,build,runner):
        require(build['pin']==PIN and build['archive']==SOURCE and runner.COUNT==1530094,'Wrong M binary')
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.count,self.metrics = {'MED':runner.COUNT},runner.metrics


def audit(root,out,old,training):
    import medium_t24 as runner
    modes,controls,_,ref = old
    source = root/'results/medium_e24.json'
    million.require_hash(source,training)
    ledger = dev.load(source)
    million.require_hash(source.with_suffix('.csv'),ledger['table_sha256'])
    prep,build,_ = runner.approved(root,ADMISSION)
    million.require_hash(out.parent/'medium-v1/medium_score.json',NESTED)
    million.require_hash(root/'rotate_draw.csv',ref['training']['draw'])
    require(ledger['prepared']==ADMISSION and ledger['build']==build and
            ledger['previous']==prep['previous']==ref['training']['training_report'] and
            all(ledger[k]==prep[k]==modes['MT'].ledger[k] for k in ('graph','draw','release','boundary','proof')) and
            set(ledger['fits'])==set(Medium.runs),'Different runner, software, T draw or unpaired fits')
    mode = Medium(build,runner)
    fits,hashes = {},{}
    for seed in SEEDS:
        name = f'MED-{seed}'
        folder = root/'runs'/name
        item = ledger['fits'][name]
        million.require_hash(folder/'fit.json',item['fit_sha256'])
        plan = dev.load(folder/'plan.json')
        require(item['plan']==plan==runner.plan(root,prep,build,name) and
                item['command']==dev.load(folder/'command.json')==prep['commands'][name] and
                item['command'][-2:]==['--mirap-m','1'],'Unapproved M command')
        fit = fits[name] = dev.fit(root,name,mode)
        _,receipt,record = fit
        control = modes['MT'].ledger['fits'][f'MT-{seed}']
        require(receipt['final']==item['final'] and item['initial']==receipt['files']['epoch-0.loupf'] and
                item['header']==record['header'] and item['init']==record['init'] and
                all(record['header'][k]==control['header'][k] for k in ('species','e0_sha256')),
                'M endpoint, vocabulary or E0 drift')
        prior.paired(controls,f'MT-{seed}',record)
        require(record['support_fnv']==control['support_fnv'] and
                all(x['angular_edges']==y['angular_edges'] for x,y in
                    zip(record['curve'],controls[f'MT-{seed}'][2]['curve'],strict=True)),
                'Changed S12 support or angular subset')
        hashes[name] = dict(fit=item['fit_sha256'],initial=item['initial'],final=receipt['final'])
    return mode,fits,dict(training_report=training,prepared=ledger['prepared'],build=PIN,graph=ledger['graph'],
                          draw=ledger['draw'],nested=NESTED,prior=prior.MT24,fits=hashes)


def score(root,out,old,study=None):
    modes,controls,archive,ref = old
    data,devices = panels(root.parent),set()
    errors,heads,points = {},{},{}
    for tag,a in (('B','BT'),('S','MT')):
        errors[tag],heads[tag] = [],[]
        for seed in SEEDS:
            name = f'{a}-{seed}'
            row,err = read_point(out,name,24,controls[name],modes[a],archive,data,devices)
            errors[tag].append(err)
            heads[tag].append(row['full'])
    require(devices=={tuple(ref['device'])},'Changed control device')
    if study is not None:
        mode,fits,signed = study
        errors['M'],heads['M'] = [],[]
        for name in mode.runs:
            row,err = dev.read_point(out,name,24,*fits[name],data,devices,mode,zbl=3)
            text = (out/name/'24/efs.log').read_text().splitlines()
            require('[S1] MIRAP-M=1' in text and '[S1] ACE backbone=0' in text,'Inactive M')
            points[name] = {'24':row}
            errors['M'].append(err)
            heads['M'].append(row['full'])
        require(devices=={tuple(ref['device'])},'Different inference hardware or driver')
    result = summary(data,errors,heads,EFFECTS if study else {'S-B':(-1,1)},SEEDS)
    for mask,row in result['force'].items():
        expected = ref['terminal']['force'][mask]['effects']['MT-BT']
        for k in ('rmse','mae','per_seed'):
            require(np.allclose(row['effects']['S-B'][k],expected[k],atol=1e-10,rtol=0),
                    (mask,k,'C comparison changed'))
    if study is None:
        return result
    return dict(training=signed,seeds=SEEDS,device=ref['device'],panel=ref['panel'],units=ref['units'],
                points=points,terminal=result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('controls','audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',help='Approved results/medium_e24.json SHA256, except for controls')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    old = prior.controls(root,out)
    if args.stage=='controls':
        result = score(root,out,old)
        print('Reproduced all historical S-B controls:',result['force']['general']['effects']['S-B']['rmse'])
        return
    require(args.training,'Missing signed M fits')
    study = audit(root,out,old,args.training)
    path = out/'audit.json'
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,study[2])
        print(dev.sha256(path))
        return
    require(dev.load(path)==study[2],'Changed M admission')
    if args.stage=='predict':
        for name in study[0].runs:
            dev.predict(root,out,name,False,study[0])
        return
    result = score(root,out,old,study)
    path = out/'medium_development_e24.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)),'Changed M score')
    print(dev.sha256(path))


if __name__=='__main__':
    main()
