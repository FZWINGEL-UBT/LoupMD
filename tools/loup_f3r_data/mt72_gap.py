#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Terminal T H72 minus E24 on the historical 2,046 pairs; no control reruns."""
import argparse
import os
from pathlib import Path

import numpy as np

import mt_gap as short
from mt_gap import ARCHIVE, HOME, M5, MARKER, digest, load, old, paired, pinned, reader, require, save

ROOT = HOME/'loup-f3r-mt-e72'
PREVIOUS = HOME/'loup-f3r-mt-gap-v1'
MT24 = '6ada6a44a38a8b7c59cec3275b567e64d2e1731689f2b7b4c5c2dd2b18bef719'
BT72 = 'e25ebbf4739c16ff86ce09319824bc3f09c65c8a9d1575e5b57c24db951cca2d'
SCORES72 = '108df33697ff5424e76c54eb89c19da81b96d26f74e7c50a03dc1290bf2e7fe7'
ARMS = ('BT24','MT24','BT72','MT72')
CONTRASTS = {'MT24-BT24':(-1,1,0,0),'MT72-BT72':(0,0,-1,1),
             'BT72-BT24':(-1,0,1,0),'MT72-MT24':(0,-1,0,1),'change':(1,-1,-1,1)}


def study(training,dose,mt,bt):
    run = load(ROOT/'results/mt_e72.json',training)
    prep = load(ROOT/'prepared.json',run['prepared'])
    build = load(ROOT/'build.json',prep['build'])
    require(run['build']==build and run['prior']==prep['prior']==bt['training'] and
            run['previous']==prep['previous']==mt['training'] and run['release']==prep['release']==M5 and
            run['proof']==prep['proof']==dose['proof'] and run['draw']==prep['draw']==dose['draw'] and
            run['epochs']==prep['epochs']==72 and run['boundary']==prep['boundary']==reader['AUDIT'],
            'different H72 training, order or E24 anchor')
    driver,models = reader['terminals'](ROOT,('MT',),prep,run,ROOT/'results/mt_e72.csv')
    before = load(short.ROOT/'results/mt_e24.json',mt['training'])
    require(digest(driver)==mt['proof']['driver'] and
            all(run['fits'][k]['initial']==before['fits'][k]['initial'] for k in models),'changed V46 or start')
    return driver,models,run


def residuals(dest,folder,proof,ref,original,dev,run):
    checks = {}
    for i,seed in enumerate(old.SEEDS):
        name = f'MT-{seed}'
        file = folder/f'{name}.matched.csv'
        with pinned(file,proof['files'][file.name]).open() as f:
            require(next(f).strip()=='# zbl=3','different V46 core')
        forces = old.report.paired.load(file,ref)
        if dev is not None:
            checks[name] = reader['check_dev'](HOME/'loup-f3r-mature/development/mt-e72',dev,
                 run['fits'][name]['final'],name,72,ref,original,forces,core=3,marker=MARKER)
        diff = forces-ref.ref
        dest[i] = np.bincount(ref.frame,np.sum(diff*diff,axis=1)).reshape(old.N,2)
    return checks


def score(args,mt,bt,pairs,sites,order,base):
    ref = old.report.pilot_panel(old.report.labels(old.PROBE/'pool.xyz'))
    require(np.array_equal(ref.length,sites.ravel()),'changed sites')
    original = np.repeat([int(r['index']) for r in pairs[::2]],sites[:,0])
    late = np.load(pinned(ARCHIVE/'errors72.npy',bt['sse']),mmap_mode='r',allow_pickle=False)
    errors = np.empty((4 if args.stage=='score' else 3,3,old.N,2))
    errors[0] = base[3]
    errors[2] = late[1,:,:len(pairs)].reshape(3,old.N,2)
    residuals(errors[1],PREVIOUS/'predictions24',mt['proof'],ref,original,None,None)
    if args.stage=='score':
        driver,_,run = study(args.training,args.dose_meta,mt,bt)
        dev = load(HOME/'loup-f3r-mature/development/mt-e72/mt_development_e72.json',args.development)
        folder = Path('predictions72')
        proof = load(folder/'predictions.json',args.predictions)
        audit = dev['training']
        require(audit['training_report']==proof['training']==args.training and
                audit['prepared']==run['prepared'] and audit['graph']==run['graph'] and
                audit['mt24']==mt['development'] and audit['bt72']==bt['development'] and
                proof['driver']==digest(driver) and proof['dose']==args.dose and
                proof['script']==digest(short.PREDICT),'different H72 release')
        for name in run['fits']:
            point = HOME/'loup-f3r-mature/development/mt-e72'/name/'72/inference.json'
            native = load(point,dev['points'][name]['72']['receipt'])
            require(native['binaries']==run['build']['builds']['86']['binaries'],'changed DEV binaries')
        checks = residuals(errors[3],folder,proof,ref,original,dev,run)
        result = paired(ARMS,errors[:,:,order],sites[order],contrasts=CONTRASTS)
    else:
        result = paired(ARMS[:3],errors[:,:,order],sites[order],contrasts={
            k:CONTRASTS[k][:3] for k in ('MT24-BT24','BT72-BT24')})
    signed = load(ARCHIVE/'score72.json',SCORES72)['matched']['full']['estimates']
    for name,value in [('BT24',mt['estimates']['BT']),('MT24',mt['estimates']['MT']),
                       ('MT24-BT24',mt['estimates']['MT-BT']),('BT72',signed['BT72']),
                       ('BT72-BT24',signed['BT72-BT24'])]:
        for field,x in value.items():
            np.testing.assert_allclose(result['estimates'][name][field],x,rtol=0,atol=1e-10)
    print('Archived BT, MT and paired changes reproduced')
    if args.stage=='score':
        save(Path('mt72_gap.json'),dict(**result,mt24=MT24,bt72=BT72,control=SCORES72,dose=args.dose,
             training=args.training,development=args.development,predictions=args.predictions,proof=proof,
             checks=checks,seeds=old.SEEDS,pairs=old.PAIRS,pool=old.POOL,script=digest(Path(__file__)),
             estimator=digest(short.SCORE),units='meV/Angstrom'))
        for key,r in result['estimates'].items():
            print(key,r['point'],r['interval'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['controls','predict','score'])
    cli.add_argument('--training')
    cli.add_argument('--development')
    cli.add_argument('--predictions')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()),'private workspace')
    require(args.stage=='predict' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pairs,archive,dose,sites,order,base = short.controls()
    mt = load(PREVIOUS/'mt_gap.json',MT24)
    bt = load(ARCHIVE/'errors72.json',BT72)
    require(bt['arms']==['BF','BT'] and archive['dose']==mt['dose']==bt['dose'] and
            mt['controls']==short.ERRORS and mt['pool']==old.POOL==bt['pool'] and
            mt['seeds']==bt['seeds']==list(old.SEEDS),'different T releases')
    counts = np.load(pinned(ARCHIVE/'visits.npy',dose['visits']),allow_pickle=False)[:,1,:,0,:old.N]
    require(np.array_equal(counts[1],3*counts[0]),'matched doses do not triple')
    args.epochs,args.dose,args.dose_meta = 72,mt['dose'],dose
    if args.stage=='predict':
        driver,models,_ = study(args.training,dose,mt,bt)
        reader['predict'](args,driver,models,panels={'matched':old.PROBE/'pool.xyz'})
    else:
        score(args,mt,bt,pairs,sites,order,base)


if __name__=='__main__':
    main()
