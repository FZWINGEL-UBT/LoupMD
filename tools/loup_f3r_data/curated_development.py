#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched V42 curation triplets on fixed long120. Only predict requires a guarded GPU."""

import argparse
import json
from pathlib import Path

import numpy as np

import development as dev
import attribution
from freeze import MASKS, ROOT, check_files, million, require

DOC = ROOT/'docs/loup_f3r'
SIGNED = {
    'angular_development.json':'1a4e82e33b769d159ef3b16a31e0c76037c911bb92e968cbfa6183b1ed2971a2',
    'integrity.json':'dca5b3e050caed3db3a2c0cde1846daa8f7f710a24ca748dff60ff2dad256650',
    'integrity.guard.json':'35f97a556a7de8b7eafafb4e1f3eaa30bbca42585cc6340bed6a4ab539cfd7dc',
    'attribution_summary.csv':'c1f988650c68a4c19de4f40ca85a79aecd2bb1cf087422d65ab2d99fa5e5bdb8',
}
SEEDS = dev.SEEDS
ARMS = ('G','S','L')
POINTS = (12,20,24)


class Curated(dev.Study):
    site_arms = ARMS

    def __init__(self, root):
        import curated
        super().__init__(root, 24, True, attribution.ANGULAR)
        self.arms = ARMS
        self.runs = tuple(f'{a}-{s}' for s in SEEDS for a in ARMS)
        self.points = POINTS
        self.count = dict.fromkeys(ARMS, self.count['P'])
        self.metrics = curated.metrics
        self.paired = curated.paired
        self.runner = dev.sha256(Path(curated.__file__))


def inputs(root, curation):
    check_files(DOC, SIGNED)
    archive = dev.load(DOC/'angular_development.json')
    million.require_hash(root/'build.json', archive['build'])
    path = root.parent/'loup-f3r-curated-v1/curation.json'
    million.require_hash(path, curation)
    manifest = dev.load(path)
    require(manifest['guard'] == SIGNED['integrity.guard.json'] and
            manifest['integrity'] == SIGNED['integrity.json'], 'Different integrity baseline')
    removed = dev.load(DOC/'integrity.guard.json')['adjacent']
    def identities(rows):
        return sorted((r['block'],r['frame'],r['uid'],r['formula']) for r in rows)
    require(identities(removed) == identities(manifest['removed']), 'Unexpected TRAIN exclusion')
    return archive, removed


def audit(root, study, curation):
    """Require all three matched runs in every seed before any new inference."""
    bindings = dict(curation=curation, runner=study.runner, prepared=dev.sha256(root/'prepared.json'))
    prepared = dev.load(root/'prepared.json')
    require(prepared['runner'] == study.runner and prepared['curation'] == curation, 'Wrong prepared release')
    million.require_hash(root/'curated_draw.csv', prepared['draw'])
    records, fits = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            run = f'{arm}-{seed}'
            records[run] = dev.fit(root, run, study)
            folder, receipt, record = records[run]
            plan = dev.load(folder/'plan.json')
            require(all(plan[k] == v for k,v in bindings.items()) and
                    dev.load(folder/'command.json') == prepared['commands'][run], 'Different TRAIN release or runner')
            if arm == 'G':
                baseline = record
                device = plan['gpu']
            else:
                study.paired(baseline,record)
                require(plan['gpu'] == device, 'Different training GPU')
            fits[run] = dict(final=receipt['final'], fit_sha256=dev.sha256(folder/'fit.json'))
    return dict(**bindings, fits=fits), records


def low_groups(cache, data, archive, removed):
    """Condition on G availability across either head, not actual sampler hits."""
    panel = data['matpes']
    support = attribution.support(cache, data)
    forms = [r['reduced_formula'] for r in panel.rows]
    def observed():
        return np.array([any(c['formula'].get(f,0) > 0 for c in support.values()) for f in forms])
    require(np.array_equal(np.flatnonzero(observed()),archive['audit']['matpes_seen_frames']),
            'Historical TRAIN support mismatch')
    for row in removed:
        f = row['formula']
        if f in forms:
            support['matpes']['formula'][f] -= 1
    available = observed()
    seen = available[panel.frame]
    source = np.array([r['source_zero_based'].split(':')[0] for r in panel.rows])[panel.frame]
    low = panel.masks[(*MASKS['low'],'full')][0]
    valid = panel.masks[(*MASKS['validation_low'],'full')][0]
    require(np.array_equal(low & (source == 'validation.parquet'), valid), 'Upstream split mismatch')
    masks = {'seen':seen, 'unseen':~seen}
    for label in ('train','validation'):
        for status in ('seen','unseen'):
            masks[f'{label}:{status}'] = (source == label+'.parquet') & masks[status]
    require(sum((m & low).sum() for k,m in masks.items() if ':' in k) == low.sum(), 'Incomplete cross-tab')
    # Reuse the signed attribution bins, including periodic self-images in CN.
    cn = np.concatenate([attribution.environments(a,np.zeros(len(a),bool))[0] for a in panel.atoms])
    near = np.linalg.norm(panel.ref, axis=1) < .1
    masks.update({'force<0.1':near, 'force>=0.1':~near, 'CN<3':cn<3, 'CN>=3':cn>=3})
    counts = {}
    for name, mask in masks.items():
        use = low & mask
        n = len(np.unique(panel.frame[use])), int(use.sum()), len(np.unique(panel.z[use]))
        panel.masks[(*MASKS['low'],name)] = use, n
        counts[name] = dict(formulas=n[0], sites=n[1], elements=n[2])
    return dict(matpes_seen_frames=np.flatnonzero(available).tolist(), low=counts)


def historical(cache, archive, data, devices):
    root = cache/'loup-f3r-angular-e24'
    out = cache/'loup-f3r-mature/development/angular-e24'
    study = dev.Study(root, 24, True, attribution.ANGULAR)
    before = []
    for seed in SEEDS:
        run = f'P-{seed}'
        signed = archive['fits'][run]
        million.require_hash(root/'runs'/run/'fit.json', signed['fit'])
        row, errors = dev.read_point(out,run,24,*dev.fit(root,run,study),data,devices,study)
        require(row == signed['points']['24'], 'Historical P prediction drift')
        before.append(errors)
    signed = [r for r in dev.report.rows(DOC/'attribution_summary.csv')
              if r['model']=='angular-e24/P' and r['mask']=='low' and (r['field'],r['level']) in
              (('CN','<3'),('force','<0.1'))]
    require(len(signed) == 2, 'Missing exploratory attribution bins')
    for r in signed:
        mask = data['matpes'].masks[(*MASKS['low'],r['field']+r['level'])][0]
        rms = dev.force_metrics(np.stack([v['matpes'][mask] for v in before]))['rmse']
        require(mask.sum() == int(r['sites']) and abs(rms-float(r['RMSE'])) < 1e-8, 'Changed attribution bin')
    return before


def score(root, out, study, bindings, archive, removed):
    current, fits = audit(root,study,bindings['curation'])
    require(current == bindings, 'Changed release after audit')
    cache = root.parent
    panels = dev.panels(cache)
    groups = low_groups(cache, panels, archive, removed)
    devices, records = set(), {}
    terminal = {a:[] for a in ARMS}
    curves = {e:{a:[] for a in ARMS} for e in POINTS[:-1]}
    for run in study.runs:
        arm = run.split('-')[0]
        points = {}
        for epoch in POINTS:
            row, errors = dev.read_point(out,run,epoch,*fits[run],panels,devices,study)
            points[str(epoch)] = row
            (terminal if epoch == 24 else curves[epoch])[arm].append(errors)
        records[run] = dict(fit=bindings['fits'][run]['fit_sha256'],points=points)
    terminal['P'] = historical(cache,archive,panels,devices)
    require(len(devices)==1,'Prediction device changed')
    published = dev.load(root/'results/curated_e24.json')['fits']
    for run, record in bindings['fits'].items():
        folder = root/'runs'/run
        require(all(published[run][k]==v for k,v in record.items()) and
                all(published[run][k]==dev.load(folder/(k+'.json')) for k in ('plan','command')),
                'Signed training report mismatch')

    def full(arm):
        source = archive['fits'] if arm == 'P' else records
        return [source[f'{arm}-{s}']['points']['24']['full'] for s in SEEDS]

    def contrast(base, arm):
        names = base,arm
        errors = terminal[base],terminal[arm]
        tag = '->'.join(names)
        force = dev.compare(panels,tag,*errors)
        splits = {name:dev.contrast(panels['matpes'],(*MASKS['low'],name),names,errors) for name in groups['low']}
        energy = dev.report.trends(full(arm),full(base))
        for r in energy.values():
            r['baseline'] = r.pop('B0')
            del r['worse_beyond_B0_rounding']
            r['increases'] = int(sum(v>0 for v in r['delta']))
        result = dict(force=force, retained=dev.compare(panels,tag,*errors,True), low=splits, ES=energy)
        if base != 'P':
            result['early_delta_rmse'] = dev.trajectory(panels,curves,names)
        return result

    primary = contrast('G','L')
    control = contrast('S','L')
    worse = [k for k,r in primary['force'].items() if r['delta_rmse'][0] > 0]
    decision = dict(worse_rmse=worse, worse_low_mae=bool(primary['force']['low']['delta_mae'][0] > 0),
                    low_beats_both=all(x['force']['low']['delta_rmse'][0] < 0 for x in (primary,control)),
                    systematic_ES_increase=[k for k,r in primary['ES'].items() if r['increases']==3])
    return dict(engine=study.engine, device=devices.pop(), build=archive['build'], training=bindings,
                training_report=dev.sha256(root/'results/curated_e24.json'), inputs=SIGNED,
                panel=dev.be.XYZ, groups=groups, epochs=POINTS, seeds=SEEDS, fits=records,
                units=archive['units'], L_minus_G=primary, L_minus_S=control, S_minus_G=contrast('G','S'),
                G_minus_historical_P_confounded=contrast('P','G'), screen=decision)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('audit','predict','score','verify'))
    cli.add_argument('root', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--curation', required=True, help='Approved curation.json SHA256')
    cli.add_argument('--runs', nargs='+')
    args = cli.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    archive, removed = inputs(root,args.curation)
    study = Curated(root)
    manifest = out/'audit.json'
    if args.stage == 'audit':
        result, _ = audit(root,study,args.curation)
        out.mkdir()
        dev.save(manifest,result)
        print(dev.sha256(manifest))
        return
    bindings = dev.load(manifest)
    require(bindings['curation']==args.curation and bindings['runner']==study.runner, 'Changed curated release')
    if args.stage == 'predict':
        require(args.runs and set(args.runs) <= set(study.runs), 'Select released curated runs only')
        for run in args.runs:
            million.require_hash(root/'runs'/run/'fit.json',bindings['fits'][run]['fit_sha256'])
            dev.predict(root,out,run,False,study)
        return
    result = score(root,out,study,bindings,archive,removed)
    path = out/'curated_development.json'
    if args.stage == 'score':
        dev.save(path,result)
    else:
        require(json.loads(json.dumps(result,allow_nan=False))==dev.load(path), 'Changed curation score')
    print(result['screen'],dev.sha256(path))


if __name__ == '__main__':
    main()
