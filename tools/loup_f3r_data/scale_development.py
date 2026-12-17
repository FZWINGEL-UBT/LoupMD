#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Frozen long120 evaluation for the V42 same-parent scale study. Guard predict only."""

import argparse
import json
from pathlib import Path

import numpy as np

import curated_development as prior
import development as dev
from freeze import MASKS, PLAN, million, require

G_RECEIPT = '45f4109e72a1aa380c787276b3c54516dd33c0d20c2c01aaafa7979af8e8fae6'
ARMS = ('G','M3','M5')
SEEDS, POINTS = prior.SEEDS, prior.POINTS
PAIRS = (('G','M5'), ('G','M3'), ('M3','M5'))


def controls(cache):
    root = cache/'loup-f3r-curated-e24'
    out = cache/'loup-f3r-mature/development/curated-e24'
    for folder in (prior.DOC,out):
        million.require_hash(folder/'curated_development.json', G_RECEIPT)
    record = dev.load(out/'curated_development.json')
    study = prior.Curated(root)
    require(record['training']['runner'] == study.runner and record['epochs'] == list(POINTS) and
            record['seeds'] == list(SEEDS), 'Different archived G protocol')
    million.require_hash(root/'results/curated_e24.json', record['training_report'])
    return root, out, record, study


def domains(cache, data, record):
    # The independent TRAIN audit must show no new formula in either scale tier.
    archive, removed = prior.inputs(cache/'loup-f3r-curated-e24',record['training']['curation'])
    groups = prior.low_groups(cache,data,archive,removed)
    require(groups == record['groups'], 'Changed G source/formula or exploratory masks')
    p = data['matpes']
    key = MASKS['low']
    low = p.masks[(*key,'full')][0]
    for name, mask in (('oxygen',p.z==8),('nonoxygen',p.z!=8)):
        use = low & mask
        n = len(np.unique(p.frame[use])), int(use.sum()), len(np.unique(p.z[use]))
        p.masks[(*key,name)] = use, n
        groups['low'][name] = dict(formulas=n[0],sites=n[1],elements=n[2])
    return groups


def release(root, record, prepared_sha, proof_sha):
    """Bind independent admission control and prepared draw lineage, not just file sizes."""
    cache = root.parent
    path = cache/'loup-f3r-scale-audit-v1/audit.json'
    million.require_hash(path,proof_sha)
    proof = dev.load(path)
    million.require_hash(root/'prepared.json',prepared_sha)
    prepared = dev.load(root/'prepared.json')
    million.require_hash(cache/'loup-f3r-scale-v1/manifest.json',proof['manifest_sha256'])
    million.require_hash(cache/'loup-f3r-scale-boundary-v1/boundary.json',proof['boundary_sha256'])
    million.require_hash(root/'scale_draw.csv',prepared['draw'])
    million.require_hash(root/'scale_uptake.csv',prepared['uptake'])
    million.require_hash(root/'build.json',record['build'])
    million.require_hash(root/'frozen.json',prepared['frozen'])
    require(proof['G_sha256']==prepared['curation']==record['training']['curation'] and
            prepared['release']==proof['manifest_sha256'] and prepared['boundary']==proof_sha,
            'Independent audit, TRAIN preparation and signed G disagree')
    for name, total in [('3M',3_000_000),('5M',5_000_000)]:
        tier = proof['tiers'][name]
        require(tier['added']==total-2_019_161 and tier['new_formulas']==tier['new_parents']==0,
                'Not the preregistered nested same-parent scale study')
    return prepared


def scale_study(root):
    import scale
    study = dev.Study(root,24,True,prior.attribution.ANGULAR)
    study.arms = study.site_arms = ARMS[1:]
    study.runs = tuple(f'{a}-{s}' for s in SEEDS for a in study.arms)
    study.count = dict.fromkeys(study.arms,study.count['P'])
    study.metrics = scale.metrics
    study.paired = scale.paired
    study.runner = dev.sha256(Path(scale.__file__))
    return study


def schedule(fits):
    """Latest complete epoch per arm within the shortest native training time per seed."""
    matched, budgets = {}, {}
    for s in SEEDS:
        curves = {a:fits[f'{a}-{s}'][2]['curve'] for a in ARMS}
        bound = min(c[-1]['train_s'] for c in curves.values())
        budgets[str(s)] = bound
        matched[str(s)] = {a:max(x['epoch'] for x in c if x['train_s']<=bound) for a,c in curves.items()}
    return matched,budgets


def audit(root, study, archive, prepared, prepared_sha, proof_sha):
    g_root, _, record, g_study = archive
    require(study.runner==prepared['runner'],'Changed scale trainer')
    bindings = {k:prepared[k] for k in ('release','boundary','curation','runner','frozen')}
    bindings['prepared'] = prepared_sha
    fits, hashes = {}, {}
    for s in SEEDS:
        for arm in ARMS:
            run = f'{arm}-{s}'
            folder = (g_root if arm=='G' else root)/'runs'/run
            if arm=='G':
                million.require_hash(folder/'fit.json', record['fits'][run]['fit'])
                g_plan = dev.load(folder/'plan.json')
                fits[run] = dev.fit(g_root,run,g_study)
            else:
                plan = dev.load(folder/'plan.json')
                require(all(plan[k]==v for k,v in bindings.items()) and
                        all(plan[k]==g_plan[k] for k in ('gpu','binaries','host')) and
                        dev.load(folder/'command.json')==prepared['commands'][run], 'Different build, recipe or host')
                fits[run] = dev.fit(root,run,study)
                study.paired(fits[f'G-{s}'][2],fits[run][2])
            hashes[run] = dict(fit_sha256=dev.sha256(folder/'fit.json'),final=fits[run][1]['final'])
    matched,budgets = schedule(fits)
    return dict(**bindings,proof=proof_sha,control=G_RECEIPT,fits=hashes,matched_time=matched,budget_s=budgets),fits


def points(run, signed):
    arm, seed = run.split('-')
    return sorted({*POINTS,signed['matched_time'][seed][arm]})


def predict(root, out, archive, study, signed, runs):
    require(runs and set(runs)<=set(signed['fits']), 'Choose released scale runs')
    for run in runs:
        source, mode = (archive[0],archive[3]) if run.startswith('G-') else (root,study)
        million.require_hash(source/'runs'/run/'fit.json',signed['fits'][run]['fit_sha256'])
        mode.points = [e for e in points(run,signed) if source==root or e not in POINTS]
        if mode.points:
            dev.predict(source,out,run,False,mode)


def predictions(out, data, archive, study, signed, fits):
    _,old,record,g_study = archive
    records, devices = {}, set()
    stages = {e:{a:[] for a in ARMS} for e in (*POINTS,'matched')}
    for run, fit in fits.items():
        arm,seed = run.split('-')
        snapshots = {}
        for e in points(run,signed):
            reuse = arm=='G' and e in POINTS
            row,errors = dev.read_point(old if reuse else out,run,e,*fit,data,devices,
                                        g_study if arm=='G' else study)
            if reuse:
                require(row==record['fits'][run]['points'][str(e)], 'Changed historical G prediction')
            snapshots[str(e)] = row
            if e in POINTS:
                stages[e][arm].append(errors)
            if e==signed['matched_time'][seed][arm]:
                stages['matched'][arm].append(errors)
        records[run] = dict(fit=signed['fits'][run]['fit_sha256'],points=snapshots)
    require(len(devices)==1,'Mixed prediction devices')
    return records,stages,devices.pop()


def compare(data, groups, records, signed, stages, pair):
    base,arm = pair
    tag = '->'.join(pair)
    def per_head(a,point):
        values = []
        for s in SEEDS:
            e = signed['matched_time'][str(s)][a] if point=='matched' else point
            values.append(records[f'{a}-{s}']['points'][str(e)]['full'])
        return values
    def contrast(point):
        errors = [stages[point][a] for a in pair]
        energy = dev.report.trends(per_head(arm,point),per_head(base,point))
        for r in energy.values():
            r['baseline'] = r.pop('B0')
            del r['worse_beyond_B0_rounding']
            r['increases'] = int(sum(v>0 for v in r['delta']))
        return dict(force=dev.compare(data,tag,*errors),ES=energy)
    result = contrast(24)
    errors = [stages[24][a] for a in pair]
    result['retained'] = dev.compare(data,tag,*errors,True)
    result['low'] = {name:dev.contrast(data['matpes'],(*MASKS['low'],name),pair,errors)
                     for name in groups['low']}
    result['early_delta_rmse'] = dev.trajectory(data,{e:stages[e] for e in POINTS[:-1]},pair)
    result['matched'] = contrast('matched')
    return result


def screen(primary):
    force = primary['force']
    resolved = [m for m in ('general','rare') if force[m]['delta_rmse'][2]<0]
    worse = [m for m,v in force.items() if v['delta_rmse'][0]>0]
    low_mae = bool(force['low']['delta_mae'][0]>0)
    energy = [k for k,v in primary['ES'].items() if v['increases']==len(SEEDS)]
    limits = PLAN['primary_delta_max_meV_A']
    return dict(resolved=resolved,worse_rmse=worse,worse_low_mae=low_mae,systematic_ES_increase=energy,
                further_scale_numeric=bool(resolved and not (worse or low_mae or energy)),
                prior_limits=limits,within_prior_margin={k:bool(force[k]['delta_rmse'][0]<=v) for k,v in limits.items()})


def score(root,out,archive,study,signed,fits):
    path = root/'results/scale_e24.json'
    ledger = dev.load(path)
    require(ledger['matched_time']==signed['matched_time'] and ledger['budget_s']==signed['budget_s'],
            'Unmatched common time points')
    for run,(folder,_,_) in fits.items():
        row = ledger['fits'][run]
        require(all(row[k]==v for k,v in signed['fits'][run].items()) and
                all(row[k]==dev.load(folder/(k+'.json')) for k in ('command','plan')), 'Wrong training receipt')
    data = dev.panels(root.parent)
    groups = domains(root.parent,data,archive[2])
    records,stages,device = predictions(out,data,archive,study,signed,fits)
    results = {f'{a}_minus_{b}':compare(data,groups,records,signed,stages,(b,a)) for b,a in PAIRS}
    return dict(engine=study.engine,build=archive[2]['build'],device=device,training=signed,
                training_report=dev.sha256(path),panel=dev.be.XYZ,groups=groups,epochs=POINTS,seeds=SEEDS,
                fits=records,units=archive[2]['units'],**results,screen=screen(results['M5_minus_G']))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('audit','predict','score','verify'))
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--prepared',required=True,help='Approved prepared.json SHA256')
    cli.add_argument('--proof',required=True,help='Independent admission audit.json SHA256')
    cli.add_argument('--runs',nargs='+')
    args = cli.parse_args()
    root,out = args.root.resolve(),args.out.resolve()
    archive = controls(root.parent)
    prepared = release(root,archive[2],args.prepared,args.proof)
    study = scale_study(root)
    path = out/'audit.json'
    if args.stage=='predict':
        signed = dev.load(path)
        require(signed['prepared']==args.prepared and signed['proof']==args.proof and signed['runner']==study.runner,
                'Different signed release')
        predict(root,out,archive,study,signed,args.runs)
        return
    signed,fits = audit(root,study,archive,prepared,args.prepared,args.proof)
    if args.stage=='audit':
        out.mkdir()
        dev.save(path,signed)
        print(dev.sha256(path),signed['matched_time'])
        return
    require(signed==dev.load(path),'Changed signed fits')
    result = score(root,out,archive,study,signed,fits)
    path = out/'scale_development.json'
    if args.stage=='score':
        dev.save(path,result)
    else:
        require(json.loads(json.dumps(result,allow_nan=False))==dev.load(path),'Changed scale score')
    print(result['screen'],dev.sha256(path))


if __name__ == '__main__':
    main()
