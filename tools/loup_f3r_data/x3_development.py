#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""X3 dynamic tranche vs M3 and G: signed final EMAs and common training time only."""

import argparse
import csv
import json
from pathlib import Path

import development as dev
import scale_development as static
from freeze import MASKS, million, require

ARMS = ('G','M3','X3')
SEEDS = dev.SEEDS
DYNAMIC = 'a5d608eead0ff1c10373c15b688551283455a0bcde1a43fede22fd1e7aa61912'
DYNAMIC_INDEX = 'cd6247da48fe3ea44f25476055fe8238cb0fa567efb56b8718ff0690d6aa65fa'


def check_formulas(cache, data):
    """Check every dynamic TRAIN formula, not just families new relative to G."""
    path = cache/'loup-f3r-dynamics-v1/index.csv'
    million.require_hash(path,DYNAMIC_INDEX)
    held = {r['reduced_formula'] for p in data.values() for r in p.rows}
    with path.open(newline='') as f:
        reader = csv.reader(f)
        col = next(reader).index('reduced_formula')
        frames = 0
        for row in reader:
            require(row[col] and row[col] not in held, 'Dynamic formula crosses long120')
            frames += 1
        require(frames==83971,'Changed dynamic count')


def admission(cache, proof_sha):
    path = cache/'loup-f3r-x3-audit-v1/audit.json'
    million.require_hash(path,proof_sha)
    proof = dev.load(path)
    dev.check_files(cache,{
        'loup-f3r-scale-overlay-v1/manifest.json':proof['overlay_sha256'],
        'loup-f3r-scale-boundary-v1/boundary.json':proof['boundary_sha256'],
        'loup-f3r-dynamics-audit-v1/audit.json':proof['dynamic_audit_sha256'],
        'loup-f3r-dynamics-v1/release.json':DYNAMIC,
        'loup-f3r-x3-v1/manifest.json':proof['manifest_sha256'],
    })
    require(proof['dynamic_release_sha256']==DYNAMIC and proof['added']==980839 and proof['substituted']==83971
            and proof['lost_formulas']==proof['lost_parents']==proof['new_long120_formulas']==0,
            'Wrong admission proof or substitution')
    return proof


def inputs(root, args):
    cache = root.parent
    archive = static.controls(cache)
    old = cache/'loup-f3r-mature/development/scale-e24'
    path = old/'scale_development.json'
    million.require_hash(path,args.primary)
    primary = dev.load(path)
    base = primary['training']
    require(base['control']==static.G_RECEIPT and primary['build']==archive[2]['build'],'Different G or native release')
    proof = admission(cache,args.proof)
    require(proof['primary_audit_sha256']==base['proof'] and proof['primary_manifest_sha256']==base['release'] and
            proof['G_sha256']==base['curation'], 'Different static arm')
    million.require_hash(root/'prepared.json',args.prepared)
    prep = dev.load(root/'prepared.json')
    require(prep['release']==proof['manifest_sha256'] and prep['boundary']==args.proof and
            prep['curation']==base['curation'], 'Different X3 data')
    dev.check_files(root,{'build.json':primary['build'],'scale_draw.csv':prep['draw'],
                          'scale_uptake.csv':prep['uptake'],'frozen.json':prep['frozen']})
    return archive,old,primary,prep


def studies(root, g_study, prep):
    import x3
    mode = static.scale_study(root)
    mode.runner = dev.sha256(Path(x3.__file__))
    require(prep['runner']==mode.runner,'Changed X3 runner')
    mode.arms = mode.site_arms = ('X3',)
    mode.runs = tuple(f'X3-{s}' for s in SEEDS)
    mode.metrics = x3.metrics
    mode.count = {'X3':mode.count['M3']}
    return {'G':g_study,'M3':static.scale_study(root.parent/'loup-f3r-scale-e24'),'X3':mode}


def run_root(root, arm):
    if arm == 'X3':
        return root
    return root.parent/('loup-f3r-scale-e24' if arm=='M3' else 'loup-f3r-curated-e24')


def audit(root, modes, primary, prep, args):
    fits,hashes,matched,budgets = {},{},{},{}
    for s in SEEDS:
        curves = {}
        for a in ARMS:
            name = f'{a}-{s}'
            source = run_root(root,a)
            folder = source/'runs'/name
            if a!='X3':
                million.require_hash(folder/'fit.json',primary['fits'][name]['fit'])
            fits[name] = dev.fit(source,name,modes[a])
            _,receipt,record = fits[name]
            hashes[name] = dict(fit_sha256=dev.sha256(folder/'fit.json'),final=receipt['final'])
            curves[a] = record['curve']
            if a=='X3':
                plan = dev.load(folder/'plan.json')
                g_plan = dev.load(fits[f'G-{s}'][0]/'plan.json')
                require(plan['prepared']==args.prepared and
                        all(plan[k]==prep[k] for k in ('runner','release','boundary','curation','frozen')) and
                        all(plan[k]==g_plan[k] for k in ('gpu','host','binaries')) and
                        dev.load(folder/'command.json')==prep['commands'][name], 'Different X3 fit or GPU')
                modes[a].paired(fits[f'G-{s}'][2],record)
                require(all(x['draw']==m['draw'] and x['uid_fnv']!=m['uid_fnv']
                            for x,m in zip(curves[a],curves['M3'],strict=True)), 'Unmatched M3 draw or missing substitution')
        seconds = min(c[-1]['train_s'] for c in curves.values())
        budgets[str(s)] = seconds
        matched[str(s)] = {a:max(r['epoch'] for r in c if r['train_s']<=seconds) for a,c in curves.items()}
    return dict(primary=args.primary,proof=args.proof,prepared=args.prepared,release=prep['release'],
                budget_s=budgets,matched_time=matched,fits=hashes),fits


def sources(out, archive, old, primary, signed, name):
    arm,seed = name.split('-')
    for e in sorted({24,signed['matched_time'][seed][arm]}):
        source = out
        if arm!='X3' and str(e) in primary['fits'][name]['points']:
            source = archive[1] if arm=='G' and e in static.POINTS else old
        yield e,source


def score(root,out,archive,old,primary,modes,signed,fits):
    path = root/'results/x3_e24.json'
    ledger = dev.load(path)
    require(ledger['matched_time']==signed['matched_time'] and ledger['budget_s']==signed['budget_s'],
            'Different common times')
    data = dev.panels(root.parent)
    check_formulas(root.parent,data)
    groups = static.domains(root.parent,data,archive[2])
    require(groups==primary['groups'],'G subgroup drift')
    devices,rows = set(),{}
    stages = {e:{a:[] for a in ARMS} for e in (24,'matched')}
    for name,fit in fits.items():
        arm,seed = name.split('-')
        row = ledger['fits'][name]
        require(all(row[k]==v for k,v in signed['fits'][name].items()) and
                all(row[k]==dev.load(fit[0]/(k+'.json')) for k in ('plan','command')), 'Training report mismatch')
        points = {}
        for e,source in sources(out,archive,old,primary,signed,name):
            point,err = dev.read_point(source,name,e,*fit,data,devices,modes[arm])
            if source!=out:
                require(point==primary['fits'][name]['points'][str(e)],'Changed G or M3 prediction')
            points[str(e)] = point
            if e==24:
                stages[24][arm].append(err)
            if e==signed['matched_time'][seed][arm]:
                stages['matched'][arm].append(err)
        rows[name] = dict(fit=signed['fits'][name]['fit_sha256'],points=points)
    require(len(devices)==1,'Mixed prediction devices')

    def contrast(base,stage):
        pair = (base,'X3')
        tag = '->'.join(pair)
        def heads(arm):
            def point(s):
                return 24 if stage==24 else signed['matched_time'][str(s)][arm]
            return [rows[f'{arm}-{s}']['points'][str(point(s))]['full'] for s in SEEDS]
        errors = [stages[stage][a] for a in pair]
        energy = dev.report.trends(heads('X3'),heads(base))
        for r in energy.values():
            r['baseline'] = r.pop('B0')
            del r['worse_beyond_B0_rounding']
            r['increases'] = int(sum(v>0 for v in r['delta']))
        result = dict(force=dev.compare(data,tag,*errors),ES=energy)
        if stage==24:
            result['matched'] = contrast(base,'matched')
            result['retained'] = dev.compare(data,tag,*errors,True)
            result['low'] = {k:dev.contrast(data['matpes'],(*MASKS['low'],k),pair,errors) for k in groups['low']}
        return result

    vs_static = contrast('M3',24)
    return dict(engine=primary['engine'],build=primary['build'],device=devices.pop(),training=signed,
                training_report=dev.sha256(path),panel=dev.be.XYZ,groups=groups,seeds=SEEDS,fits=rows,
                units=primary['units'],X3_minus_M3=vs_static,X3_minus_G=contrast('G',24),
                screen=static.screen(vs_static))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--primary',required=True,help='Published scale_development.json SHA256')
    cli.add_argument('--prepared',required=True,help='X3 prepared.json SHA256')
    cli.add_argument('--proof',required=True,help='Independent X3 audit.json SHA256')
    cli.add_argument('--runs',nargs='+')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    archive,old,primary,prep = inputs(root,args)
    modes = studies(root,archive[3],prep)
    path = out/'audit.json'
    if args.stage=='predict':
        signed = dev.load(path)
        require(args.runs and set(args.runs)<=set(signed['fits']) and
                all(signed[k]==getattr(args,k) for k in ('proof','prepared','primary')), 'Changed experiment')
        for name in args.runs:
            arm = name.split('-')[0]
            mode = modes[arm]
            mode.points = [e for e,source in sources(out,archive,old,primary,signed,name) if source==out]
            if not mode.points:
                continue
            source = run_root(root,arm)
            million.require_hash(source/'runs'/name/'fit.json',signed['fits'][name]['fit_sha256'])
            dev.predict(source,out,name,False,mode)
        return
    signed,fits = audit(root,modes,primary,prep,args)
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['matched_time'])
        return
    require(dev.load(path)==signed,'Changed signed fits')
    result = score(root,out,archive,old,primary,modes,signed,fits)
    path = out/'x3_development.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(json.loads(json.dumps(result,allow_nan=False))==dev.load(path),'Changed X3 result')
    print(result['screen'],dev.sha256(path))


if __name__ == '__main__':
    main()
