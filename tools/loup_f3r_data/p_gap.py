#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""P versus C: six terminal predictions and the immutable E24 matched panel."""
import argparse
import os
from pathlib import Path

import numpy as np

import mt_gap as historical
from mt_gap import HOME, M5, MARKER, digest, load, old, paired, pinned, reader, require, save
from mt72_gap import MT24, PREVIOUS, residuals

ROOT = HOME/'loup-f3r-p-e24'
DEV = HOME/'loup-f3r-mature/development/p-e24'
SOURCE = '1c10e9fae67cb036cbacb5829ed4df9b593eeb38'
ARMS = ('B-C','S-C','B-P','S-P')
CONTRASTS = {'S-C minus B-C':(-1,1,0,0),'S-P minus B-P':(0,0,-1,1),
             'B P-C':(-1,0,1,0),'S P-C':(0,-1,0,1),'change':(1,-1,-1,1)}


def study(training,dose,mt):
    run = load(ROOT/'results/p_e24.json',training)
    prep = load(ROOT/'prepared.json',run['prepared'])
    build = load(ROOT/'build.json',prep['build'])
    require(run['recipe']==prep['recipe']=='P' and
            run['controls']==prep['controls']=={'BT':historical.E24,'MT':mt['training']} and
            run['build']==build and build['pin']==SOURCE and run['release']==prep['release']==M5 and
            run['proof']==prep['proof']==dose['proof'] and run['draw']==prep['draw']==dose['draw'] and
            run['epochs']==prep['epochs']==24 and run['boundary']==prep['boundary']==reader['AUDIT'],
            'different sampling proof, schedule or engine')
    driver,models = reader['terminals'](ROOT,('BT','MT'),prep,run,ROOT/'results/p_e24.csv')
    previous = {'BT':load(HOME/'loup-f3r-rotate-e24/results/rotate_e24.json',historical.E24),
                'MT':load(historical.ROOT/'results/mt_e24.json',mt['training'])}
    for name in models:
        initial = previous[name[:2]]['fits'][name]['initial']
        require(run['fits'][name]['initial']==initial,'different start: '+name)
        pinned(ROOT/'runs'/name/'epoch-0.loupf',initial)
    return driver,models,run


def forecasts(args,dose,mt,errors,ref,original):
    driver,models,run = study(args.training,dose,mt)
    folder = Path('predictions24')
    proof = load(folder/'predictions.json',args.predictions)
    dev = load(DEV/'p_development_e24.json',args.development)
    require(dev['training']['training_report']==proof['training']==args.training and
            proof['driver']==digest(driver) and proof['script']==digest(historical.PREDICT) and
            proof['dose']==args.dose,'wrong terminal handoff')
    checks = {}
    for i,name in enumerate(models):
        core,marker = (2,None) if name.startswith('BT-') else (3,MARKER)
        file = folder/f'{name}.matched.csv'
        with pinned(file,proof['files'][file.name]).open() as stream:
            require(next(stream).strip()==f'# zbl={core}','different core: '+name)
        pred = old.report.paired.load(file,ref)
        checks[name] = reader['check_dev'](DEV,dev,run['fits'][name]['final'],name,24,ref,original,
                                           pred,core=core,marker=marker)
        inference = load(DEV/name/'24/inference.json',checks[name]['inference'])
        require(any(inference['binaries']==b['binaries'] for b in run['build']['builds'].values()),
                'unapproved DEV driver')
        diff = pred-ref.ref
        errors[2+i//3,i%3] = np.bincount(ref.frame,np.sum(diff*diff,axis=1)).reshape(old.N,2)
    return proof,checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('controls','predict','score'))
    cli.add_argument('--training')
    cli.add_argument('--predictions')
    cli.add_argument('--development')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()),'private workspace')
    require(args.stage=='predict' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pairs,archive,dose,sites,order,base = historical.controls()
    mt = load(PREVIOUS/'mt_gap.json',MT24)
    require(mt['controls']==historical.ERRORS and mt['dose']==archive['dose'] and
            mt['estimator']==digest(historical.SCORE),'different signed control')
    args.dose,args.epochs = archive['dose'],24
    if args.stage=='predict':
        driver,models,_ = study(args.training,dose,mt)
        reader['predict'](args,driver,models,panels={'matched':old.PROBE/'pool.xyz'})
        return
    ref = old.report.pilot_panel(old.report.labels(old.PROBE/'pool.xyz'))
    require(np.array_equal(ref.length,sites.ravel()),'changed sites')
    original = np.repeat([int(r['index']) for r in pairs[::2]],sites[:,0])
    n = 4 if args.stage=='score' else 2
    errors = np.empty((n,3,old.N,2))
    errors[0] = base[3]
    residuals(errors[1],PREVIOUS/'predictions24',mt['proof'],ref,original,None,None)
    if n==4:
        proof,checks = forecasts(args,dose,mt,errors,ref,original)
    contrasts = CONTRASTS if n==4 else {'S-C minus B-C':(-1,1)}
    result = paired(ARMS[:n],errors[:,:,order],sites[order],contrasts=contrasts)
    for label,control in zip(('B-C','S-C','S-C minus B-C'),('BT','MT','MT-BT')):
        for field,value in result['estimates'][label].items():
            np.testing.assert_allclose(value,mt['estimates'][control][field],rtol=0,atol=1e-10)
    print('Archived BT, MT and C difference reproduced')
    if n==4:
        save(Path('p_gap.json'),dict(**result,controls=MT24,dose=args.dose,training=args.training,
             development=args.development,predictions=args.predictions,proof=proof,checks=checks,
             visits=dose['terminal']['T24']['matched'],seeds=old.SEEDS,pairs=old.PAIRS,pool=old.POOL,
             script=digest(Path(__file__)),estimator=digest(historical.SCORE),units='meV/Angstrom'))
        for key,r in result['estimates'].items():
            print(key,r['point'],r['interval'])


if __name__=='__main__':
    main()
