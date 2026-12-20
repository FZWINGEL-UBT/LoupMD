#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Full mixed T24, C only. Reuse signed older residuals; no control inference."""
import argparse
import json
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

import mt_gap as historical
from mt_gap import HOME, M5, digest, load, old, paired, pinned, reader, require, save
from mt72_gap import MT24, PREVIOUS, residuals
from rotate_gap import records

BINARY_RELEASE = 'eaafa5618866956eda23caa0d23969793a87f080ab606fb74a9167a8ba928114'
M_GAP = 'fcf3fc71e614228bd3b022d62eb7be5321a10d69b06774eb643313f09da5884e'
M_ARCHIVE = HOME/'loup-f3r-medium-gap-v1'
HELD = '7243014908c51b808e7fb6a1a76260763b6fb024fbdc32f74c245b06fb034432'
ARMS = ('B','S','M','F')
CONTRASTS = {'S-B':(-1,1),'M-S':(0,-1,1),'M-B':(-1,0,1),
             'F-M':(0,0,-1,1),'F-B':(-1,0,0,1),'F-S':(0,-1,0,1)}


@dataclass(frozen=True)
class Trial:
    name: str
    arm: str
    switch: str
    marker: str
    core: int


MEDIUM = Trial('medium','MED','--mirap-m','[S1] MIRAP-M=1',3)
FACTO = Trial('facto','FT','--facto-s','[S1] FACTO-S=1',4)


def work(root,tag,run):
    rows = records(pinned(root/f'results/{tag}_e24.csv',run['table_sha256']))
    fields = ('updates','structures','atoms','s1_edges','s2_edges','tail_edges')
    return {(r['seed'],r['epoch']):tuple(r[k] for k in fields) for r in rows}


def study(training,dose,mt,trial,build_sha=None):
    root = HOME/f'loup-f3r-{trial.name}-e24'
    table = root/f'results/{trial.name}_e24.csv'
    run = load(table.with_suffix('.json'),training)
    prep = load(root/'prepared.json',run['prepared'])
    build = load(root/'build.json',prep['build'])
    require(run['build']==build,'different native package')
    if trial==MEDIUM:
        native = load(HOME/'loup-f3r-medium-run-v1/results/medium.json',BINARY_RELEASE)['build']
        require(build['pin']==native['pin'] and
                all(build['builds'][sm]['binaries']==v for sm,v in native['binaries'].items()),'different V47')
    else:
        require(prep['build']==build_sha,'different V48 release')
        for sm in ('86','89'):
            for tool in ('loup_f_train','loup_f_forces'):
                pinned(root/f'src{sm}/tools/loup_f_gate1/bin'/tool,build['builds'][sm]['binaries'][tool])
    require(run['release']==prep['release']==M5 and run['epochs']==prep['epochs']==24 and
            run['proof']==prep['proof']==dose['proof'] and run['draw']==prep['draw']==dose['draw'] and
            run['boundary']==prep['boundary']==reader['AUDIT'],'different mixed T24 schedule')
    driver,models = reader['terminals'](root,(trial.arm,),prep,run,table)
    small = load(historical.ROOT/'results/mt_e24.json',mt['training'])
    require(work(root,trial.name,run)==work(historical.ROOT,'mt',small),'different graph work')
    for seed in old.SEEDS:
        name = f'{trial.arm}-{seed}'
        a,b = run['fits'][name],small['fits'][f'MT-{seed}']
        require(a['plan']['initial_G']==b['plan']['initial_G'] and
                all(a['header'][k]==b['header'][k] for k in ('e0_sha256','species')),'different initialization')
        require(a['command'][1:]==[trial.switch if k=='--mirap-s' else k for k in b['command'][1:]],
                'different C recipe or initialization')
        pinned(root/'runs'/name/'epoch-0.loupf',a['initial'])
    return driver,models,run


def predictions(trial,root,release,inputs,ref,original,dest):
    driver,models,run = inputs
    folder = root/'predictions24'
    development = HOME/f'loup-f3r-mature/development/{trial.name}-e24'
    proof = load(folder/'predictions.json',release['predictions'])
    dev = load(development/f'{trial.name}_development_e24.json',release['development'])
    require(dev['training']['training_report']==proof['training']==release['training'] and
            proof['driver']==digest(driver) and
            proof['script']==digest(root/'tools/loup_f3r_data'/historical.PREDICT.name) and
            proof['dose']==release['dose'],'different prediction or DEV handoff')
    checks = {}
    for i,name in enumerate(models):
        file = folder/f'{name}.matched.csv'
        with pinned(file,proof['files'][file.name]).open() as stream:
            require(next(stream).strip()==f'# zbl={trial.core}','different model core')
        pred = old.report.paired.load(file,ref)
        checks[name] = reader['check_dev'](development,dev,run['fits'][name]['final'],name,24,ref,original,
                                          pred,core=trial.core,marker=trial.marker)
        point = load(development/name/'24/inference.json',checks[name]['inference'])
        require(any(point['binaries']==b['binaries'] for b in run['build']['builds'].values()),
                'different DEV binary')
        diff = pred-ref.ref
        dest[i] = np.bincount(ref.frame,np.sum(diff*diff,axis=1)).reshape(old.N,2)
    return proof,checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--facto',action='store_true',help='Use the separate FACTO-S reconstruction')
    cli.add_argument('--build',help='Approved FACTO-S build.json SHA-256; required for prediction and score')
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
    trial = FACTO if args.facto else MEDIUM
    if args.stage=='controls':
        args.training = historical.E24
        reader['study'](args,dose)
        historical.study(mt['training'],dose)
    else:
        inputs = study(args.training,dose,mt,trial,args.build)
        if args.facto:
            held = load(HOME/'loup-f3r-facto-gap-v1/facto_gap_held.json',HELD)
            require(Path.cwd()==HOME/'loup-f3r-facto-gap-sm86-v1' and
                    held['training']==args.training and held['build']==args.build and
                    held['pool']==old.POOL and held['pairs']==old.PAIRS and
                    digest(inputs[0])==held['dev_forces'],'not the same-device FT supplement')
        if args.stage=='predict':
            reader['predict'](args,*inputs[:2],panels={'matched':old.PROBE/'pool.xyz'})
            return
    ref = old.report.pilot_panel(old.report.labels(old.PROBE/'pool.xyz'))
    require(np.array_equal(ref.length,sites.ravel()),'changed sites')
    original = np.repeat([int(r['index']) for r in pairs[::2]],sites[:,0])
    n = 2+int(args.facto)+int(args.stage=='score')
    errors = np.empty((n,3,old.N,2))
    errors[0] = base[3]
    residuals(errors[1],PREVIOUS/'predictions24',mt['proof'],ref,original,None,None)
    extra = {}
    if args.facto:
        med = load(M_ARCHIVE/'medium_gap.json',M_GAP)
        require(med['controls']==MT24 and med['dose']==args.dose,'different M comparison')
        previous = study(med['training'],dose,mt,MEDIUM)
        proof_m,checks_m = predictions(MEDIUM,M_ARCHIVE,med,previous,ref,original,errors[2])
        require(proof_m==med['proof'] and checks_m==med['checks'],'different archived M predictions')
        extra.update(medium=M_GAP,build=args.build)
    if args.stage=='score':
        if args.facto:
            log = Path('guard.log')
            before,inside = (json.loads(line) for line in log.read_text().splitlines() if line.startswith('{'))
            require(before==inside and inside['host']=='trillian' and inside['sm']=='86' and
                    inside['binaries']['loup_f_forces']==held['dev_forces'] and
                    args.development==held['development'],'different FT dispatch')
            extra.update(runtime=inside,guard=digest(log),held=HELD,scope='same-device supplement')
        proof,checks = predictions(trial,Path.cwd(),vars(args),inputs,ref,original,errors[-1])
    effects = {k:w+(0,)*(n-len(w)) for k,w in CONTRASTS.items() if len(w)<=n}
    result = paired(ARMS[:n],errors[:,:,order],sites[order],contrasts=effects)
    for key,label in (('B','BT'),('S','MT'),('S-B','MT-BT')):
        for field,value in result['estimates'][key].items():
            np.testing.assert_allclose(value,mt['estimates'][label][field],rtol=0,atol=1e-10)
    if args.facto:
        for key,item in med['estimates'].items():
            for field,value in item.items():
                np.testing.assert_allclose(result['estimates'][key][field],value,rtol=0,atol=1e-10)
    print('Reproduced signed controls and contrasts:',ARMS[:n-int(args.stage=='score')])
    if args.stage=='score':
        save(Path(f'{trial.name}_gap.json'),dict(**result,**extra,controls=MT24,dose=args.dose,training=args.training,
             development=args.development,predictions=args.predictions,proof=proof,checks=checks,
             visits=dose['terminal']['T24']['matched'],seeds=old.SEEDS,pairs=old.PAIRS,pool=old.POOL,
             script=digest(Path(__file__)),estimator=digest(historical.SCORE),units='meV/Angstrom'))
        for key,r in result['estimates'].items():
            print(key,r['point'],r['interval'])


if __name__=='__main__':
    main()
