#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MIRAP-M on T24, recipe C only. Score one EMA per fit, not a selection curve."""

import argparse
import importlib.util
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
    arm,option = 'MED','--mirap-m'
    engine,source = PIN,SOURCE

    def __init__(self,build,runner):
        require(build['pin']==PIN and build['archive']==SOURCE and runner.COUNT==1530094,'Wrong M binary')
        self.binaries = {f'8.{sm[1]}':build['builds'][sm]['binaries'] for sm in ('86','89')}
        self.count,self.metrics = {'MED':runner.COUNT},runner.metrics


def audit(root,out,old,training):
    # The V48 caller also imports medium_t24. Load the signed V47 reader
    # under a separate module name, never the active campaign's revision.
    path = root/'tools/loup_f3r_screen/medium_t24.py'
    million.require_hash(path,'f23d43cecdf925ce041f59885db20e4ad2eb3ce46e91100cd9612a3fb2e64243')
    spec = importlib.util.spec_from_file_location('signed_medium_t24',path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    million.require_hash(out.parent/'medium-v1/medium_score.json',NESTED)
    prep,build,_ = runner.approved(root,ADMISSION)
    mode = Medium(build,runner)
    return admit(root,old,training,root/'results/medium_e24.json',ADMISSION,runner,mode,prep,build)


def admit(root,old,training,source,admission,runner,mode,prep,build):
    modes,controls,_,ref = old
    million.require_hash(source,training)
    ledger = dev.load(source)
    million.require_hash(source.with_suffix('.csv'),ledger['table_sha256'])
    million.require_hash(root/'rotate_draw.csv',ref['training']['draw'])
    require(ledger['prepared']==admission and ledger['build']==build and
            ledger['previous']==prep['previous']==ref['training']['training_report'] and
            all(ledger[k]==prep[k]==modes['MT'].ledger[k] for k in ('graph','draw','release','boundary','proof')) and
            set(ledger['fits'])==set(mode.runs),'Different runner, software, T draw or unpaired fits')
    fits,hashes = {},{}
    for seed in SEEDS:
        name = f'{mode.arm}-{seed}'
        folder = root/'runs'/name
        item = ledger['fits'][name]
        million.require_hash(folder/'fit.json',item['fit_sha256'])
        plan = dev.load(folder/'plan.json')
        require(item['plan']==plan==runner.plan(root,prep,build,name) and
                item['command']==dev.load(folder/'command.json')==prep['commands'][name] and
                item['command'][-2:]==[mode.option,'1'],'Unapproved training command')
        fit = fits[name] = dev.fit(root,name,mode)
        _,receipt,record = fit
        control = modes['MT'].ledger['fits'][f'MT-{seed}']
        require(receipt['final']==item['final'] and item['initial']==receipt['files']['epoch-0.loupf'] and
                item['header']==record['header'] and item['init']==record['init'] and
                all(record['header'][k]==control['header'][k] for k in ('species','e0_sha256')),
                'Endpoint, vocabulary or E0 drift')
        prior.paired(controls,f'MT-{seed}',record)
        if mode.arm=='MED':
            require(record['support_fnv']==control['support_fnv'] and
                    all(x['angular_edges']==y['angular_edges'] for x,y in
                        zip(record['curve'],controls[f'MT-{seed}'][2]['curve'],strict=True)),
                    'Changed S12 support or angular subset')
        else:
            require(mode.arm=='FT' and ledger['medium']==prep['medium']==runner.MEDIUM and
                    not record['header'].get('s12_sha256') and
                    all('angular_edges' not in x for x in record['curve']),'Not a pure 6 Å FT run')
        hashes[name] = dict(fit=item['fit_sha256'],initial=item['initial'],final=receipt['final'])
    history = {'nested':NESTED} if mode.arm=='MED' else {'medium':ledger['medium']}
    return mode,fits,dict(training_report=training,prepared=ledger['prepared'],build=mode.engine,
                          graph=ledger['graph'],draw=ledger['draw'],**history,prior=prior.MT24,fits=hashes)


def score(root,out,old,study=None,*,facto=None):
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
    def add(tag,folder,release,zbl,marker):
        mode,fits,_ = release
        errors[tag],heads[tag] = [],[]
        records = {}
        for name in mode.runs:
            row,err = dev.read_point(folder,name,24,*fits[name],data,devices,mode,zbl=zbl)
            text = (folder/name/'24/efs.log').read_text().splitlines()
            require(marker in text and '[S1] ACE backbone=0' in text,f'Inactive {tag}')
            records[name] = {'24':row}
            errors[tag].append(err)
            heads[tag].append(row['full'])
        require(devices=={tuple(ref['device'])},'Different inference hardware or driver')
        return records
    effects = {'S-B':(-1,1)}
    if study is not None:
        points = add('M',out,study,3,'[S1] MIRAP-M=1')
        signed = study[2]
        effects = EFFECTS
    if facto is not None:
        folder,release,reference = facto
        require(points==reference['points'] and signed==reference['training'],'Changed M prediction records')
        points = add('F',folder,release,4,'[S1] FACTO-S=1 reconstruction')
        signed = release[2]
        effects = {k:(*v,0) for k,v in EFFECTS.items()}
        effects.update({'F-M':(0,0,-1,1),'F-B':(-1,0,0,1),'F-S':(0,-1,0,1)})
    result = summary(data,errors,heads,effects,SEEDS)
    for mask,row in result['force'].items():
        expected = ref['terminal']['force'][mask]['effects']['MT-BT']
        for k in ('rmse','mae','per_seed'):
            require(np.allclose(row['effects']['S-B'][k],expected[k],atol=1e-10,rtol=0),
                    (mask,k,'C comparison changed'))
            if facto is not None:
                for key in EFFECTS:
                    expected_m = reference['terminal']['force'][mask]['effects'][key][k]
                    require(np.allclose(row['effects'][key][k],expected_m,atol=1e-10,rtol=0),
                            (mask,key,k,'M comparison changed'))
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
