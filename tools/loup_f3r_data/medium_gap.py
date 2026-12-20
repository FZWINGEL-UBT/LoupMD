#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Full mixed T24, C only. Reuse the two historical controls; no control inference."""
import argparse
import os
from pathlib import Path

import numpy as np

import mt_gap as historical
from mt_gap import HOME, M5, digest, load, old, paired, pinned, reader, require, save
from mt72_gap import MT24, PREVIOUS, residuals
from rotate_gap import records

ROOT = HOME/'loup-f3r-medium-e24'
DEV = HOME/'loup-f3r-mature/development/medium-e24'
BINARY_RELEASE = 'eaafa5618866956eda23caa0d23969793a87f080ab606fb74a9167a8ba928114'
ARMS = ('B','S','M')
CONTRASTS = {'S-B':(-1,1,0),'M-S':(0,-1,1),'M-B':(-1,0,1)}


def work(root,tag,run):
    rows = records(pinned(root/f'results/{tag}_e24.csv',run['table_sha256']))
    fields = ('updates','structures','atoms','s1_edges','s2_edges','tail_edges')
    return {(r['seed'],r['epoch']):tuple(r[k] for k in fields) for r in rows}


def study(training,dose,mt):
    run = load(ROOT/'results/medium_e24.json',training)
    prep = load(ROOT/'prepared.json',run['prepared'])
    build = load(ROOT/'build.json',prep['build'])
    native = load(HOME/'loup-f3r-medium-run-v1/results/medium.json',BINARY_RELEASE)['build']
    require(run['build']==build and build['pin']==native['pin'] and
            all(build['builds'][sm]['binaries']==v for sm,v in native['binaries'].items()),'different V47')
    require(run['release']==prep['release']==M5 and run['epochs']==prep['epochs']==24 and
            run['proof']==prep['proof']==dose['proof'] and run['draw']==prep['draw']==dose['draw'] and
            run['boundary']==prep['boundary']==reader['AUDIT'],'different mixed T24 schedule')
    driver,models = reader['terminals'](ROOT,('MED',),prep,run,ROOT/'results/medium_e24.csv')
    small = load(historical.ROOT/'results/mt_e24.json',mt['training'])
    require(work(ROOT,'medium',run)==work(historical.ROOT,'mt',small),'different graph work')
    for seed in old.SEEDS:
        name = f'MED-{seed}'
        a,b = run['fits'][name],small['fits'][f'MT-{seed}']
        require(a['plan']['initial_G']==b['plan']['initial_G'] and
                all(a['header'][k]==b['header'][k] for k in ('e0_sha256','species')),'different initialization')
        require(a['command'][1:]==['--mirap-m' if k=='--mirap-s' else k for k in b['command'][1:]],
                'different C recipe or initialization')
        pinned(ROOT/'runs'/name/'epoch-0.loupf',a['initial'])
    return driver,models,run


def predictions(args,models,driver,run,ref,original,dest):
    folder = Path('predictions24')
    proof = load(folder/'predictions.json',args.predictions)
    dev = load(DEV/'medium_development_e24.json',args.development)
    require(dev['training']['training_report']==proof['training']==args.training and
            proof['driver']==digest(driver) and proof['script']==digest(historical.PREDICT) and
            proof['dose']==args.dose,'different prediction or DEV handoff')
    checks = {}
    for i,name in enumerate(models):
        file = folder/f'{name}.matched.csv'
        with pinned(file,proof['files'][file.name]).open() as stream:
            require(next(stream).strip()=='# zbl=3','different M core')
        pred = old.report.paired.load(file,ref)
        checks[name] = reader['check_dev'](DEV,dev,run['fits'][name]['final'],name,24,ref,original,
                                          pred,core=3,marker='[S1] MIRAP-M=1')
        point = load(DEV/name/'24/inference.json',checks[name]['inference'])
        require(any(point['binaries']==b['binaries'] for b in run['build']['builds'].values()),
                'different DEV binary')
        diff = pred-ref.ref
        dest[i] = np.bincount(ref.frame,np.sum(diff*diff,axis=1)).reshape(old.N,2)
    return proof,checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('controls','predict','score'))
    cli.add_argument('--training')
    cli.add_argument('--development')
    cli.add_argument('--predictions')
    args = cli.parse_args()
    require(Path.cwd().parent==HOME and os.environ['TMPDIR']==str(Path.cwd()),'private workspace')
    require(args.stage=='predict' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    pairs,archive,dose,sites,order,base = historical.controls()
    mt = load(PREVIOUS/'mt_gap.json',MT24)
    require(mt['controls']==historical.ERRORS and mt['dose']==archive['dose'] and
            mt['estimator']==digest(historical.SCORE),'different signed control')
    args.dose,args.epochs = archive['dose'],24
    if args.stage=='controls':
        args.training = historical.E24
        reader['study'](args,dose)
        historical.study(mt['training'],dose)
    else:
        driver,models,run = study(args.training,dose,mt)
        if args.stage=='predict':
            reader['predict'](args,driver,models,panels={'matched':old.PROBE/'pool.xyz'})
            return
    ref = old.report.pilot_panel(old.report.labels(old.PROBE/'pool.xyz'))
    require(np.array_equal(ref.length,sites.ravel()),'changed sites')
    original = np.repeat([int(r['index']) for r in pairs[::2]],sites[:,0])
    n = 3 if args.stage=='score' else 2
    errors = np.empty((n,3,old.N,2))
    errors[0] = base[3]
    residuals(errors[1],PREVIOUS/'predictions24',mt['proof'],ref,original,None,None)
    if n==3:
        proof,checks = predictions(args,models,driver,run,ref,original,errors[2])
    result = paired(ARMS[:n],errors[:,:,order],sites[order],contrasts=CONTRASTS if n==3 else {'S-B':(-1,1)})
    for key,label in (('B','BT'),('S','MT'),('S-B','MT-BT')):
        for field,value in result['estimates'][key].items():
            np.testing.assert_allclose(value,mt['estimates'][label][field],rtol=0,atol=1e-10)
    print('Archived BT, MT and their paired contrast reproduced')
    if n==3:
        save(Path('medium_gap.json'),dict(**result,controls=MT24,dose=args.dose,training=args.training,
             development=args.development,predictions=args.predictions,proof=proof,checks=checks,
             visits=dose['terminal']['T24']['matched'],seeds=old.SEEDS,pairs=old.PAIRS,pool=old.POOL,
             script=digest(Path(__file__)),estimator=digest(historical.SCORE),units='meV/Angstrom'))
        for key,r in result['estimates'].items():
            print(key,r['point'],r['interval'])


if __name__=='__main__':
    main()
