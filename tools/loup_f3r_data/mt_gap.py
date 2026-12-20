#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""One fixed historical panel, three new MT terminal calls. No refit or control inference."""
import argparse
import os
from pathlib import Path
import runpy

import numpy as np

import scale_gap as old
from rotate_gap import HOME, M5, digest, load, pinned, require, save

ARCHIVE = HOME/'loup-f3r-rotate-gap-v1'
ROOT = HOME/'loup-f3r-mt-e24'
ERRORS = '519ee060573ee1423ab1395b151d71d69ad50d7e46c4877f89c84b414891071a'
SCORES = '9661fdfd3434fc0343fe8b5fd894b547d02a7c68b6338ad34643c7856ba88f72'
E24 = '02a1b04972cdffcd209fea6d06418ed5a5f9a63f4d1bd5acccc3150d404900b5'
MARKER = '[S1] MIRAP-S=1'
ARMS = ('RT','BT','MT')
CONTRASTS = {'MT-BT':(0,-1,1),'MT-RT':(-1,0,1)}
PREDICT = Path(__file__).with_name('rotate_gap.predict.py')
SCORE = Path(__file__).with_name('rotate_gap.score.py')
reader = runpy.run_path(str(PREDICT))
paired = runpy.run_path(str(SCORE))['paired']


def controls():
    pairs = old.probe()
    archive = load(ARCHIVE/'errors24.json',ERRORS)
    dose = load(ARCHIVE/'dose.json',archive['dose'])
    require(archive['training']==E24 and archive['seeds']==list(old.SEEDS) and archive['arms']==['RF','RT','BF','BT']
            and dose['pairs']==old.PAIRS and dose['pool']==archive['pool']==old.POOL and dose['common']==old.N,
            'different controls or historical population')
    counts = np.load(pinned(ARCHIVE/'visits.npy',dose['visits']),mmap_mode='r',allow_pickle=False)[0,1,:,0,:old.N]
    require(np.isin(counts,[7,8]).all() and counts.sum(axis=1).tolist()==dose['terminal']['T24']['matched']['total'],
            'changed exact T exposure')
    sites = np.array([int(r['sites']) for r in pairs]).reshape(old.N,2)
    require(np.array_equal(sites[:,0],sites[:,1]) and sites[:,0].sum()==27721,'different matching')
    order = np.argsort([r['reduced_formula'] for r in pairs[::2]])
    sse = np.load(pinned(ARCHIVE/'errors24.npy',archive['sse']),mmap_mode='r',allow_pickle=False)
    return pairs,archive,dose,sites,order,sse[:,:,:len(pairs)].reshape(4,3,old.N,2)


def regression(archive,sites,order,sse):
    prior = load(ARCHIVE/'score24.json',SCORES)
    require(prior['e24']==ERRORS and prior['dose']==archive['dose'],'wrong archived comparison')
    signed = prior['matched']['full']
    exact = paired(tuple(archive['arms']),sse[:,:,order],sites[order])
    require(exact==signed,'historical E24 score or interval changed')
    # Exercise a non-square contrast on existing fits, independently of any MT predictions.
    subset = paired(('RT','BF','BT'),sse[1:,:,order,:],sites[order],contrasts={'BT-RT':(-1,0,1)})
    for key,item in subset['estimates'].items():
        for field,value in item.items():
            np.testing.assert_allclose(value,signed['estimates'][key][field],rtol=0,atol=1e-10)
    print('Historical paired E24 estimates, intervals and reduced-arm regression passed')


def study(training,dose):
    run = load(ROOT/'results/mt_e24.json',training)
    prep = load(ROOT/'prepared.json',run['prepared'])
    build = load(ROOT/'build.json',prep['build'])
    require(run['build']==build and run['prior']==prep['prior']==E24 and run['release']==prep['release']==M5 and
            run['proof']==prep['proof']==dose['proof'] and run['draw']==prep['draw']==dose['draw'] and
            run['epochs']==prep['epochs']==24 and run['boundary']==prep['boundary']==reader['AUDIT'],
            'different training release')
    driver,models = reader['terminals'](ROOT,('MT',),prep,run,ROOT/'results/mt_e24.csv')
    return driver,models,run


def score(args,driver,models,run,pairs,sites,order,sse):
    path = HOME/'loup-f3r-mature/development/mt-e24'
    dev = load(path/'mt_development_e24.json',args.development)
    out = Path('predictions24')
    proof = load(out/'predictions.json',args.predictions)
    require(dev['training']['training_report']==proof['training']==args.training and dev['engine']==run['build']['pin']
            and proof['driver']==digest(driver) and proof['dose']==args.dose and proof['script']==digest(PREDICT),
            'wrong prediction or DEV handoff')
    ref = old.report.pilot_panel(old.report.labels(old.PROBE/'pool.xyz'))
    require(np.array_equal(ref.length,sites.ravel()),'changed sites')
    original = np.repeat([int(r['index']) for r in pairs[::2]],sites[:,0])
    checks = {}
    errors = np.empty((3,3,old.N,2))
    errors[:2] = sse[1::2]  # RT and BT, never the base-sampler controls
    for i,name in enumerate(models):
        file = out/f'{name}.matched.csv'
        with pinned(file,proof['files'][file.name]).open() as f:
            require(next(f).strip()=='# zbl=3','wrong V46 core')
        pred = old.report.paired.load(file,ref)
        checks[name] = reader['check_dev'](path,dev,run['fits'][name]['final'],name,24,ref,original,pred,
                                          core=3,marker=MARKER)
        diff = pred-ref.ref
        errors[2,i] = np.bincount(ref.frame,np.sum(diff*diff,axis=1)).reshape(old.N,2)
    result = paired(ARMS,errors[:,:,order],sites[order],contrasts=CONTRASTS)
    signed = load(ARCHIVE/'score24.json',SCORES)['matched']['full']['estimates']
    for a in ARMS[:2]:
        for field,value in result['estimates'][a].items():
            np.testing.assert_allclose(value,signed[a][field],rtol=0,atol=1e-10)
    save(Path('mt_gap.json'),dict(**result,controls=ERRORS,baseline=SCORES,dose=args.dose,training=args.training,
         development=args.development,predictions=args.predictions,proof=proof,checks=checks,seeds=old.SEEDS,
         pairs=old.PAIRS,pool=old.POOL,script=digest(Path(__file__)),estimator=digest(SCORE),units='meV/Angstrom'))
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
    require(args.stage=='predict' or os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only stage')
    pairs,archive,dose,sites,order,sse = controls()
    if args.stage=='controls':
        args.training,args.epochs = E24,24
        reader['study'](args,dose)
        regression(archive,sites,order,sse)
        return
    args.dose,args.epochs = archive['dose'],24
    driver,models,run = study(args.training,dose)
    if args.stage=='predict':
        reader['predict'](args,driver,models,panels={'matched':old.PROBE/'pool.xyz'})
    else:
        score(args,driver,models,run,pairs,sites,order,sse)


if __name__=='__main__':
    main()
