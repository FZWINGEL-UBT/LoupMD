#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""MT72 vs BT72 and the paired change from the completed E24 schedules."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np

import mirap_development as m
from mirap_development import HEADS, SEEDS, check_files, dev, million, require, rot

BT72 = '58d7e33ec53bff34340388563e600bebafa57e27f56810eea60c167030df7f24'
MT24 = '2126eefec976b248b4ee9cea524f48167dbdc6a5acd09789ae317fddc0bd2673'
CENSUS = '0b52b9abc204d01051682af1bd6347f9b95b9b4bd3da970d9626f82aec8b0013'
ARMS = ('BT','MT')
CELLS = ('BT24','MT24','BT72','MT72')
EFFECTS = {'MT72-BT72':(0,0,-1,1), 'MT24-BT24':(-1,1,0,0),
           'BT72-BT24':(-1,0,1,0), 'MT72-MT24':(0,-1,0,1), 'interaction':(1,-1,-1,1)}


def history(root,out):
    """Authenticate the actual historical prediction rows, not just their pooled scores."""
    def archive(study,e,digest):
        folder = out.parent/f'{study}-e{e}'
        path = folder/f'{study}_development_e{e}.json'
        million.require_hash(path,digest)
        return folder,dev.load(path)
    rb,b24 = archive('rotate',24,m.alt.E24_DEV)
    _,ct = archive('ct',24,m.CT_DEV)
    old,mt = archive('mt',24,MT24)
    long,b72 = archive('rotate',72,BT72)
    require(mt['device']==b72['device'] and mt['panel']==b72['panel']==dev.be.XYZ and
            mt['training']['prior']==b72['training']['e24']==m.alt.E24_DEV,'Different prior DEV panel or build')
    roots = {'BT24':root.parent/'loup-f3r-rotate-e24','MT24':root.parent/'loup-f3r-mt-e24',
             'BT72':root.parent/'loup-f3r-rotate-e72','MT72':root}
    base = b24['training']['training_report']
    _,_,b = rot.study(roots['BT24'],24,base)
    bt,_,h = rot.study(roots['BT72'],72,b72['training']['training_report'],b24)
    s = m.Mirap(roots['MT24'],mt['training']['training_report'],base,ct)
    modes = dict(BT24=b,MT24=s,BT72=h)
    fits,known = {},{}
    for cell,mode in modes.items():
        source,record = (long,b72) if cell=='BT72' else (old,mt)
        for seed in SEEDS:
            name = f'{cell[:2]}-{seed}'
            signed = record['training']['fits'][name]
            million.require_hash(roots[cell]/'runs'/name/'fit.json',signed['fit'])
            fit = fits[cell,seed] = dev.fit(roots[cell],name,mode)
            require(fit[1]['final']==signed['final'],'Historical checkpoint changed')
            for e,row in record['points'][name].items():
                folder = source
                if cell=='BT24' and e in b24['points'][name]:
                    require(b24['points'][name][e]==row,'Reused E24 point differs')
                    folder = rb
                known[cell,seed,int(e)] = folder,row
    return roots,modes,fits,known,mt,b72,bt


def schedule(fits,horizon):
    budgets,epochs,paired,entries = {},{},[],{}
    for seed in SEEDS:
        group = {a:fits[a+str(horizon),seed] for a in ARMS}
        devices = {dev.load(f[0]/'plan.json')['gpu'] for f in group.values()}
        if len(devices)==1:
            paired.append(seed)
        cap = budgets[str(seed)] = min(f[2]['curve'][-1]['train_s'] for f in group.values())
        epochs[str(seed)] = {}
        for a,(_,receipt,record) in group.items():
            c = record['curve']
            e = max(r['epoch'] for r in c if r['train_s']<=cap)
            t = c[e-1]['train_s']
            epochs[str(seed)][a] = e
            entries[f'{a}-{seed}'] = dict(epoch=e,train_s=t,fraction=t/cap,
                next_s=c[e]['train_s'] if e<horizon else None,terminal_s=c[-1]['train_s'],
                wall_s=receipt['wall_s'],normalization_s=record.get('normalization_s'))
    return dict(paired_seeds=paired,budget_s=budgets,matched_time=epochs,endpoints=entries)


def late(fits,cell):
    """Unweighted OLS over native EMA monitor readings, not an extrapolation."""
    x = np.arange(-6,7)
    def stats(y):
        return dict(e60=y[0],e66=y[6],e72=y[-1],slope_per_epoch=(x@y)/(x@x))
    curves = [fits[cell,s][2]['curve'][59:72] for s in SEEDS]
    require(all([r['epoch'] for r in c]==list(range(60,73)) for c in curves),'Missing late monitor')
    result = {}
    for h in HEADS:
        for k in 'EFS':
            values = np.asarray([[row['valid'][h][k] for row in c] for c in curves])
            result[h+'_'+k] = dict(per_seed=[stats(v) for v in values],
                                   pooled=stats(np.sqrt((values*values).mean(axis=0))))
    return result


def admit(root,training,refs):
    import mt72
    _,modes,fits,_,mt,b72,bt = refs
    path = root/'results/mt_e72.json'
    million.require_hash(path,training)
    ledger = dev.load(path)
    million.require_hash(path.with_suffix('.csv'),ledger['table_sha256'])
    million.require_hash(root/'prepared.json',ledger['prepared'])
    p = dev.load(root/'prepared.json')
    check_files(root,{'build.json':p['build'],'frozen.json':p['frozen'],'rotate_draw.csv':p['draw'],
                      'census.json':CENSUS})
    require(ledger['prior']==p['prior']==b72['training']['training_report'] and
            ledger['previous']==p['previous']==mt['training']['training_report'] and
            ledger['graph']==p['graph']==CENSUS and p['runner']==dev.sha256(Path(mt72.__file__)) and
            p['mt_runner']==modes['MT24'].prepared['runner'] and
            ledger['build']==dev.load(root/'build.json')==modes['MT24'].ledger['build'] and
            all(ledger[k]==p[k]==bt[k] for k in ('epochs','proof','draw','boundary','release','curation')),
            'Different training release, reader, draw or model')
    census = dev.load(root/'census.json')
    edges = {(r['seed'],r['epoch']):r for r in census['epochs']}
    require(census['previous_census_sha256']==m.CENSUS and census['horizon']==72 and
            census['prior_fit_sha256']==p['prior'] and census['mt_e24_sha256']==p['previous'] and
            len(edges)==len(census['epochs'])==216,'Different horizon census')
    mode = modes['MT72'] = copy(modes['MT24'])
    mode.epochs,mode.metrics = 72,mt72.metrics
    hashes = {}
    for s in SEEDS:
        name = f'MT-{s}'
        item,ref = ledger['fits'][name],bt['fits'][f'BT-{s}']
        folder = root/'runs'/name
        million.require_hash(folder/'fit.json',item['fit_sha256'])
        plan = dev.load(folder/'plan.json')
        cmd = dev.load(folder/'command.json')
        old = modes['MT24'].ledger['fits'][name]
        expected = old['command'][1:]
        expected[expected.index('--epochs')+1] = '72'
        require(item['plan']==plan==mt72.plan(root,p,s,plan['host']) and
                plan['paired_clock']==(plan['gpu']==ref['plan']['gpu']) and
                cmd==item['command']==p['commands'][name] and cmd[1:]==expected,'Wrong MT72 recipe or pairing')
        fit = fits['MT72',s] = dev.fit(root,name,mode)
        _,receipt,record = fit
        require(receipt['final']==item['final'] and record['header']==item['header']==old['header'] and
                record['init']==old['init'] and receipt['files']['epoch-0.loupf']==item['initial']==old['initial'],
                'Different MT scratch start, frozen S12 or terminal')
        baseline = fits['BT72',s]
        require(baseline[1]['files']['epoch-0.loupf']==fits['BT24',s][1]['files']['epoch-0.loupf'],
                'Different BT scratch start')
        for row,b in zip(record['curve'],baseline[2]['curve'],strict=True):
            g = edges[s,row['epoch']]
            require(all(row[k]==b[k]==g[k] for k in ('draw','uid_fnv','parent_fnv','low_fnv','slot_fnv','atoms'))
                    and all(row[k]==b[k] for k in ('epoch','structures','updates','tail_edges')) and
                    all(row[k]==g[k] for k in ('s1_edges','s2_edges','angular_edges')) and
                    b['s1_edges']==b['s2_edges']==g['edges'],'Different slot or graph')
        hashes[name] = dict(fit=item['fit_sha256'],initial=item['initial'],final=receipt['final'])
    times = {str(n):schedule(fits,n) for n in (24,72)}
    require(all(times['72'][k]==ledger[k] for k in ('matched_time','budget_s')) and
            times['72']['paired_seeds']==ledger['paired_clock_seeds'],'Wrong BT72/MT72 clock')
    return dict(training_report=training,prepared=ledger['prepared'],graph=CENSUS,mt24=MT24,bt72=BT72,
                fits=hashes,clocks=times)


def points(signed,cell,seed):
    horizon = cell[2:]
    clock = signed['clocks'][horizon]
    epochs = {int(horizon)}
    if seed in clock['paired_seeds']:
        epochs.add(clock['matched_time'][str(seed)][cell[:2]])
    return sorted(epochs)


def score(root,out,history,signed):
    roots,modes,fits,known,mt,_,_ = history
    data = m.panels(root.parent)
    devices,rows,observed = set(),{},{}
    for cell in CELLS:
        for s in SEEDS:
            name = f'{cell[:2]}-{s}'
            for e in points(signed,cell,s):
                folder,expected = known.get((cell,s,e),(out,None))
                row,err = m.read_point(folder,name,e,fits[cell,s],modes[cell],{},data,devices)
                if expected is not None:
                    require(row==expected,'Archived DEV prediction changed')
                observed[cell,s,e] = row['full'],err
                if cell.endswith('72'):
                    rows.setdefault(name,{})[str(e)] = row
    require(devices=={tuple(mt['device'])},'Different inference hardware or driver')
    def summarize(cells,seeds,contrasts,clock=None):
        heads,errors = {},{}
        for cell in cells:
            records = [observed[cell,s,clock[str(s)][cell[:2]] if clock else int(cell[2:])] for s in seeds]
            heads[cell],errors[cell] = zip(*records)
        return m.summary(data,errors,heads,contrasts,seeds)
    timed = {}
    for h,c in signed['clocks'].items():
        if c['paired_seeds']:
            timed[h] = summarize(('BT'+h,'MT'+h),c['paired_seeds'],{'MT'+h+'-BT'+h:(-1,1)},c['matched_time'])
    return dict(training=signed,seeds=SEEDS,device=mt['device'],panel=dev.be.XYZ,units=mt['units'],points=rows,
                terminal=summarize(CELLS,SEEDS,EFFECTS),common_time=timed,
                late_valid={a:late(fits,a) for a in ('BT72','MT72')})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--training',required=True,help='Approved results/mt_e72.json SHA256')
    cli.add_argument('--seed',type=int,choices=SEEDS)
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    refs = history(root,out)
    signed = admit(root,args.training,refs)
    path = out/'audit.json'
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['clocks']['72'])
        return
    require(dev.load(path)==signed,'Changed MT72 admission')
    if args.stage=='predict':
        require(args.seed in SEEDS,'Choose one signed seed')
        roots,modes,_,known,*_ = refs
        for cell in CELLS:
            mode = modes[cell]
            mode.points = [e for e in points(signed,cell,args.seed) if (cell,args.seed,e) not in known]
            if mode.points:
                require(cell.endswith('72'),'Missing historical E24 clock prediction')
                dev.predict(roots[cell],out,f'{cell[:2]}-{args.seed}',False,mode)
        return
    result = score(root,out,refs,signed)
    path = out/'mt_development_e72.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(dev.load(path)==json.loads(json.dumps(result,allow_nan=False)),'Changed MT72 comparison')
    print(dev.sha256(path))


if __name__=='__main__':
    main()
