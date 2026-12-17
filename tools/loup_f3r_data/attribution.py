#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU replay of terminal force errors. No fit, prediction, draw or locked evaluation.

Use the signed releases described in docs/loup_f3r/ATTRIBUTION.md. The entire
comparison is required: individual successful fits are not selectable here.
"""

import argparse
import csv
from pathlib import Path
import platform

import ase
from ase.data import chemical_symbols, covalent_radii
from ase.neighborlist import neighbor_list
import numpy as np

import development as dev
from freeze import DOC, HEADS, MASKS, PLAN, ROOT, million, require, rows
import force_residuals
import influence

DOCS = ROOT/'docs/loup_f3r'
SEEDS = dev.SEEDS
ANGULAR = 'fe1c4d6c62a9da08246b85798f6c6236d0ad9bad'
KR = 'matpes-20240214_558928_4'
GAP = {'pairs.csv': 'c6f2ec8e4ee4997b48e99665747b2ace272a9ed4d29843cd970a6b377e7f0860',
       'pool.xyz': 'd000cf66a4b3f675879a90829f65b85b26cd5c3bb4126c894e942861ec666b39'}


def terminal(cache, panels, archive, tag, epoch, directory):
    root = cache/('loup-f3r-'+tag)
    out = cache/'loup-f3r-mature/development'/directory
    angular = tag == 'angular-e24'
    study = dev.Study(root, epoch, angular, ANGULAR if angular else None)
    path = DOCS/f'{study.name}_development.json'
    million.require_hash(out/path.name, dev.sha256(path))
    signed = dev.load(path)
    require(signed['audit'] == archive['audit'] and signed['engine'] == study.engine and
            signed['seeds'] == list(SEEDS) and signed['epochs'][-1] == epoch, path)
    devices = set()
    for arm in study.arms:
        fits = []
        for seed in SEEDS:
            run = f'{arm}-{seed}'
            record = signed['fits'][run]
            million.require_hash(root/'runs'/run/'fit.json', record['fit'])
            point, err = dev.read_point(out, run, epoch, *dev.fit(root, run, study), panels, devices, study)
            require(point == record['points'][str(epoch)], f'{tag}/{run}: terminal receipt mismatch')
            fits.append(err)
        yield f'{tag}/{arm}', {h:np.stack([f[h] for f in fits]) for h in HEADS}
    require(len(devices) == 1, 'Mixed inference devices')


def reference(cache, panels):
    key = 'cross117_models.csv'
    million.require_hash(DOC/key, PLAN['docs_sha256'][key])
    ref = PLAN['reference']
    result = {}
    for h, panel in panels.items():
        r, = [r for r in rows(key) if r['head'] == h and r['fit'] == ref]
        require(r['model_sha256'] == dev.be.models.CHECKPOINTS[ref], 'Wrong GRACE model')
        path = cache/PLAN['reference_path']/(h+'.csv')
        million.require_hash(path, r['force_sha256'])
        result[h] = dev.paired.load(path, panel) - panel.ref
    return result


def support(cache, panels):
    # Use Integrity's one-pass census. Do not retain hundreds of thousands of unrelated formulas.
    forms = {r['reduced_formula'] for p in panels.values() for r in p.rows} | {'F2Kr1'}
    path = cache/'loup-f3r-integrity/v1/support.csv'
    million.require_hash(path, dev.load(DOCS/'integrity.json')['sha256']['support.csv'])
    counts = {h:{k:{} for k in ('element','pair','compressed','high','formula')} for h in HEADS}
    with path.open(newline='') as f:
        reader = csv.reader(f)
        require(next(reader) == ['head','kind','key','parents','frames'], 'Wrong TRAIN census')
        for head, kind, key, parents, frames in reader:
            if kind == 'formula' and key not in forms:
                continue
            if kind != 'formula':
                key = int(key)
            table = counts[head][kind]
            require(key not in table and 0 < int(parents) <= int(frames), 'Invalid support row')
            table[key] = int(parents)
    return counts


def environments(atoms, rare):
    # ASE Cordero radii (doi:10.1039/B801115J), as in radial_coordination.cpp.
    # CN counts images. For the pair proxy use distinct basis sites only, so it
    # can be joined to the TRAIN parent census without creating self contacts.
    z = atoms.numbers
    r = covalent_radii[z]
    i, j, d = neighbor_list('ijd', atoms, np.nextafter(np.maximum(1.2*r,.5), np.inf))
    ratio = d/(r[i]+r[j])
    cn = np.bincount(i[ratio <= 1.2], minlength=len(z))
    compressed = (ratio <= .8) | (d < 1)
    eligible = (i != j) & (~rare[i] | ((z[j] != 1) & compressed))
    # If two distinct sites compete, a more distant large-radius partner
    # can have the smaller ratio. Beyond 1.2 use all images via the MIC below.
    eligible &= (ratio <= 1.2) | rare[i]
    order = np.lexsort((j, z[j], ratio, i))
    order = order[eligible[order]]
    sites, first = np.unique(i[order], return_index=True)
    partner = np.full(len(z), -1)
    partner[sites] = j[order[first]]
    require(np.all(partner[rare] >= 0), 'Rare endpoint lacks non-H compressed contact')
    missing = np.flatnonzero(partner < 0)
    if len(missing) and len(z) > 1:
        # Outside the CN shell, use the actual closest scaled distinct image.
        dist = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dist, np.inf)
        partner[missing] = np.argmin(dist[missing]/(r[missing,None]+r), axis=1)
    a, b = np.minimum(z,z[partner]), np.maximum(z,z[partner])
    pair = np.where(partner < 0, 0, 100*a+b)
    contact = np.zeros(len(z), dtype=bool)
    contact[sites] = compressed[order[first]]
    if len(missing) and len(z) > 1:
        contact[missing] = dist[missing,partner[missing]] < 1
    return cn, pair, contact


def features(panel, counts, seen_frames):
    p = panel
    rare = (p.masks[(*MASKS['rare'],'full')][0] if p.head == 'omat24' else np.zeros(len(p.z), bool))
    start = np.r_[0, p.length.cumsum()]
    env = [environments(a, rare[start[i]:start[i+1]]) for i,a in enumerate(p.atoms)]
    cn, pair, contact = (np.concatenate(v) for v in zip(*env))
    local = counts[p.head]
    forms = [r['reduced_formula'] for r in p.rows]
    seen = np.array([any(f in c['formula'] for c in counts.values()) for f in forms])
    require(np.array_equal(np.flatnonzero(seen), seen_frames), 'Formula support disagrees with TRAIN audit')
    info = dict(source=np.array([r['source_zero_based'].split(':')[0] for r in p.rows])[p.frame],
                species=np.array(chemical_symbols)[p.z], pair=pair, cn=cn, contact=contact,
                seen=seen[p.frame], force=np.linalg.norm(p.ref, axis=1))
    for kind in ('element','pair','compressed','high'):
        keys = p.z if kind == 'element' else pair
        info[kind+'_parents'] = np.array([local[kind].get(k,0) if k else -1 for k in keys])
    return info


def pair_name(key):
    a,b = divmod(int(key),100)
    return chemical_symbols[a]+'-'+chemical_symbols[b] if key else 'no distinct site'


def bins(x, edges):
    labels = [f'<{edges[0]}', *(f'{a}..<{b}' for a,b in zip(edges, edges[1:])), f'>={edges[-1]}']
    return np.array(labels)[np.searchsorted(edges, x, side='right')]


def groups(info):
    yield 'all', 'all', np.arange(len(info['force']))
    fields = dict(source=info['source'], force=bins(info['force'], [.1,.5,2,5,10,20]),
                  species=info['species'], pair=info['pair'], CN=bins(info['cn'], [3,6,9,13]),
                  compressed=info['contact'], formula_seen=info['seen'], force_ge5=info['force'] >= 5)
    for key in ('element_parents','pair_parents','compressed_parents','high_parents'):
        values = info[key]
        fields[key] = np.where(values < 0, 'NA', bins(values, [1,10,100]))
    for field, labels in fields.items():
        keys, inv, count = np.unique(labels, return_inverse=True, return_counts=True)
        for k, idx in zip(keys, np.split(np.argsort(inv), count.cumsum()[:-1]), strict=True):
            yield field, pair_name(k) if field == 'pair' else str(k), idx


def breakdown(mask, model, frame, stats, seed, partitions):
    total, ext, pos = stats[:,[0,5,9]].sum(axis=0)
    for field, level, idx in partitions:
        sse, par, signed, var, dot, grace, avg, _, _, positive = stats[idx].sum(axis=0)
        n = len(idx)
        yield dict(mask=mask, model=model, field=field, level=level, sites=n,
                   formulas=len(np.unique(frame[idx])), population=n/len(frame), SSE_share=sse/total,
                   RMSE=1000*np.sqrt(sse/(3*n)), GRACE=1000*np.sqrt(grace/(3*n)),
                   excess_MSE_contribution=1e6*(sse-grace)/(3*len(frame)),
                   net_excess_share=(sse-grace)/(total-ext) if total != ext else '',
                   positive_excess_share=positive/pos if pos else '',
                   parallel_share=par/sse if sse else '', transverse_share=(sse-par)/sse if sse else '',
                   mean_parallel=1000*signed/n, seed_variance_share=var/sse if sse else '',
                   shared_MSE=1e6*(sse-var)/(3*n), cosine_GRACE=dot/np.sqrt(avg*grace) if avg*grace else '',
                   **{f'RMSE_{s}':1000*np.sqrt(x) for s,x in zip(SEEDS,seed[idx].mean(axis=0))})


def concentration(mask, model, panel, frame, info, stats, seed):
    ids, inv = np.unique(frame, return_inverse=True)
    for unit in ('site','formula'):
        loss = seed if unit == 'site' else np.column_stack([np.bincount(inv,x) for x in seed.T])
        pooled = loss.mean(axis=1)
        order = np.argsort(-pooled, kind='stable')
        n = (len(order)+99)//100
        tops = np.argsort(-loss, axis=0, kind='stable')[:n]
        recurrence = np.bincount(tops.ravel(), minlength=len(order))
        yield dict(mask=mask, model=model, unit=unit, count=len(order), top_1pct=n,
                   SSE_top1=pooled[order[0]]/pooled.sum(), SSE_top5=pooled[order[:5]].sum()/pooled.sum(),
                   SSE_top_1pct=pooled[order[:n]].sum()/pooled.sum(),
                   recurrent=int((recurrence == 3).sum()), SSE_recurrent=pooled[recurrence == 3].sum()/pooled.sum(),
                   one_seed_only=int((recurrence == 1).sum()),
                   SSE_one_seed_only=pooled[recurrence == 1].sum()/pooled.sum())
    # All sites in each high-SSE formula count, not just its worst site.
    for rank,k in enumerate(order[:5], 1):
        idx = np.flatnonzero(inv == k)
        worst = idx[np.argmax(stats[idx,0])]
        row = panel.rows[ids[k]]
        yield dict(mask=mask, model=model, rank=rank, parent=row['parent'], formula=row['reduced_formula'],
                   source=info['source'][worst], sites=len(idx), SSE_share=pooled[k]/pooled.sum(),
                   RMSE=1000*np.sqrt(pooled[k]/len(idx)), GRACE=1000*np.sqrt(stats[idx,5].mean()/3),
                   worst_species=info['species'][worst], worst_pair=pair_name(info['pair'][worst]),
                   worst_pair_parents=info['pair_parents'][worst], worst_high_parents=info['high_parents'][worst],
                   worst_force=info['force'][worst], top_1pct_seeds=recurrence[k],
                   **{f'RMSE_{s}':1000*np.sqrt(x/len(idx)) for s,x in zip(SEEDS,loss[k])})


def contrasts(mask, frame, losses):
    for base, new in [('e100/B0','e100/P'), ('angular-e24/B0','angular-e24/Q'),
                      ('angular-e24/P','angular-e24/Q'), ('e24/P','e100/P')]:
        a,b = losses[base], losses[new]
        change = b-a
        by_formula = np.column_stack([np.bincount(frame,x) for x in change.T])[np.unique(frame)]
        for unit, values in [('site',change), ('formula',by_formula)]:
            pooled = values.mean(axis=1)
            improved = np.all(values < 0,axis=1)
            worse = np.all(values > 0,axis=1)
            yield dict(mask=mask, baseline=base, candidate=new, unit=unit, count=len(values),
                       pooled_better=np.count_nonzero(pooled < 0), better_all_seeds=improved.sum(),
                       worse_all_seeds=worse.sum(), delta_MSE=1e6*pooled.sum()/len(frame),
                       better_all_contribution=1e6*pooled[improved].sum()/len(frame),
                       worse_all_contribution=1e6*pooled[worse].sum()/len(frame))


def controlled(mask, model, frame, info, seed, grace):
    # Standardize both populations to the smaller site count in each overlapping
    # source x quarter-octave force bin. Deleting a formula updates both means
    # in all its cells while holding those target weights fixed.
    force = info['force']
    octaves = np.floor(4*np.log2(np.maximum(.025,force))).astype(int)
    _, cell = np.unique(np.column_stack((np.unique(info['source'], return_inverse=True)[1], octaves)),
                        axis=0, return_inverse=True)
    loss = np.column_stack((seed.mean(axis=1), grace, force, seed))
    for field, limit in [('pair_parents',100), ('high_parents',10)]:
        count = info[field]
        eligible = count >= 0
        if field == 'high_parents':
            eligible &= info['contact'] & (force >= 5)
        sparse = count < limit
        error = loss[:,0]
        total = error.sum()
        sparse_sse = error[eligible & sparse].sum()
        base = dict(mask=mask, model=model, field=field, limit=limit,
                    sparse=int((eligible & sparse).sum()), dense=int((eligible & ~sparse).sum()),
                    sparse_SSE_share=sparse_sse/total,
                    perfect_sparse_gain=1000*(np.sqrt(total/len(frame))-np.sqrt((total-sparse_sse)/len(frame))))
        code = 2*cell + (~sparse).astype(int)
        n = 2*(cell.max()+1)
        groups, idx = np.unique(np.column_stack((code[eligible],frame[eligible])), axis=0, return_inverse=True)
        support = np.bincount(groups[:,0], minlength=n).reshape(-1,2)
        pop = np.bincount(code[eligible], minlength=n).reshape(-1,2)
        weights = np.where(support.min(axis=1) >= 5, pop.min(axis=1), 0)
        keep = eligible & (weights[cell] > 0)
        out = dict(cells=np.count_nonzero(weights), sparse_kept=int((keep & sparse).sum()),
                   dense_kept=int((keep & ~sparse).sum()), sparse_force='', dense_force='',
                   sparse_RMSE='', dense_RMSE='', delta='', GRACE_delta='', omit_min='', omit_max='',
                   equalized_gain='', equalized_SSE_share='',
                   **{f'delta_{s}':'' for s in SEEDS})
        if weights.any():
            w = weights/weights.sum()
            sizes = pop.ravel()
            sums = np.column_stack([np.bincount(code[eligible], x[eligible], minlength=n) for x in loss.T])
            means = sums/np.maximum(sizes,1)[:,None]
            target = np.stack([w @ means[j::2] for j in (0,1)])
            rms = 1000*np.sqrt(target)
            # Exact leave-one-formula influence, not an atom-level error bar.
            q, f = groups.T
            m = np.bincount(idx)
            removed = np.bincount(idx, loss[eligible,0])
            change = w[q//2]*(m*means[q,0]-removed)/np.maximum(sizes[q]-m,1)
            shift = np.bincount(2*f+q%2, change, minlength=2*(frame.max()+1)).reshape(-1,2)
            omitted = 1000*np.sqrt(target[:,0]+shift[np.unique(frame[keep])])
            delta = omitted[:,0]-omitted[:,1]
            # A different estimand: what if every supported sparse site had
            # its dense cell's MSE? Leave all non-overlap sites untouched.
            covered = keep & sparse
            saved = (error[covered]-means[2*cell[covered]+1,0]).sum()
            out.update(equalized_gain=1000*(np.sqrt(total/len(frame))-np.sqrt((total-saved)/len(frame))),
                       equalized_SSE_share=saved/total)
            out.update(sparse_force=target[0,2], dense_force=target[1,2], sparse_RMSE=rms[0,0],
                       dense_RMSE=rms[1,0], delta=rms[0,0]-rms[1,0], GRACE_delta=rms[0,1]-rms[1,1],
                       omit_min=delta.min(), omit_max=delta.max(),
                       **{f'delta_{s}':d for s,d in zip(SEEDS,rms[0,3:]-rms[1,3:])})
        yield base | out


def gap(cache, models, panel, sparse):
    root = cache/'loup-f3r-e100-gap'
    matched = root/'matched'
    dev.check_files(matched, GAP)
    pairs = dev.report.rows(matched/'pairs.csv')
    frames = dev.report.labels(matched/'pool.xyz')
    pool = dev.report.pilot_panel(frames)
    indices = np.array([int(r['index']) for r in pairs[::2]])
    require(len(indices) == 2046 and len(set(indices)) == len(indices) and
            all(r['uid'] == panel.rows[i]['uid'] for r,i in zip(pairs[::2],indices)) and
            np.array_equal(pool.length[::2], pool.length[1::2]), 'Wrong matched pairs')
    use = pool.frame%2 == 0
    dev_sites = np.flatnonzero(np.isin(panel.frame, indices))
    require(np.array_equal(panel.ref[dev_sites],pool.ref[use]), 'Changed matched DEV labels')
    n = pool.length[::2]
    peak = np.array([float(r['peak_eVA']) for r in pairs[::2]])
    fields = dict(all=np.repeat('all',len(n)), temperature=[r['temperature_K'] for r in pairs[::2]],
                  peak=bins(peak,[4,8,16]), DEV_sparse=np.logical_or.reduceat(sparse[dev_sites],np.r_[0,n.cumsum()[:-1]]))
    for tag,epoch,folder,table in [('e100',100,root,'train_gap_e100.csv'),
                                    ('e24',24,root/'short','train_gap_e100_short.csv')]:
        ledger = dev.report.rows(DOCS/table)
        for arm in dev.ARMS:
            model = f'{tag}/{arm}'
            row, = [r for r in ledger if r['model'] == f'{arm}-E{epoch}']
            require(row['panel_sha256'] == GAP['pairs.csv'], 'Changed matched panel')
            loss = np.zeros(len(pool.ref))
            for k,(seed,digest) in enumerate(zip(SEEDS,row['predictions_sha256'].split(';'),strict=True)):
                path = folder/f'pred/{arm}-{epoch}-{seed}.csv'
                million.require_hash(path, digest)
                err = dev.paired.load(path,pool)-pool.ref
                discrepancy = np.sqrt(np.mean((err[use]-models[model]['omat24'][k,dev_sites])**2))
                require(discrepancy < 1e-5, f'Wrong matched EMA: {model}/{seed}')
                loss += np.sum(err**2, axis=1)/(3*len(SEEDS))
            totals = np.bincount(pool.frame,loss).reshape(-1,2)
            full = 1000*np.sqrt(totals.sum(axis=0)/n.sum())
            require(np.allclose(full, [float(row[k]) for k in ('dev_RMSE','train_RMSE')], atol=1e-8, rtol=0), table)
            for field,levels in fields.items():
                for level in np.unique(levels):
                    take = np.asarray(levels) == level
                    a,b = 1000*np.sqrt(totals[take].sum(axis=0)/n[take].sum())
                    yield dict(model=model, field=field, level=level, pairs=take.sum(), sites=n[take].sum(),
                               DEV=a, TRAIN=b, gap=a-b, DEV_SSE_share=totals[take,0].sum()/totals[:,0].sum(),
                               TRAIN_SSE_share=totals[take,1].sum()/totals[:,1].sum())


def validation(counts):
    # These are peak-only logs. A non-peak KrF2 result is censored, not zero.
    peaks = []
    for name in ('pretrain_e100','angular_e24'):
        studies = ['pretrain_e24',name] if name == 'pretrain_e100' else [name]
        actual = [r for s in studies for r in influence.terminal(DOCS/(s+'.json'))]
        published = dev.report.rows(DOCS/(name+'_influence.csv'))
        require([{k:str(v) for k,v in row.items()} for row in actual] == published, 'Changed VALID influence')
        peaks.extend(r for r in actual if r['head'] == 'matpes' and r['arm'] in dev.TRIPLET)
    return dict(peak_only=peaks, KrF2_uid=KR, KrF2_top=sum(r['uid'] == KR for r in peaks),
                TRAIN_parents={h:dict(Kr=c['element'].get(36,0), F=c['element'].get(9,0),
                                      KrF=c['pair'].get(936,0), compressed=c['compressed'].get(936,0),
                                      high=c['high'].get(936,0), KrF2=c['formula'].get('F2Kr1',0))
                               for h,c in counts.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cache',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    cache = args.cache.resolve(strict=True)
    archive = dev.archived_e24(cache/'loup-f3r-e100')
    panels = dev.panels(cache)
    counts = support(cache, panels)
    internal = validation(counts)
    models = {}
    for config in [('e100',100,'e100'), ('angular-e24',24,'angular-e24'), ('e24',24,'by-formula')]:
        models.update(terminal(cache, panels, archive, *config))
    external = reference(cache, panels)
    outputs = {key:[] for key in ('groups','concentration','outliers','controls','contrasts','gap')}
    for h,panel in panels.items():
        seen = archive['audit']['matpes_seen_frames'] if h == 'matpes' else []
        info = features(panel, counts, seen)
        if h == 'omat24':
            sparse = (info['pair_parents'] >= 0) & (info['pair_parents'] < 100)
            outputs['gap'].extend(gap(cache, models, panel, sparse))
        for mask,key in MASKS.items():
            if h != key[0]:
                continue
            selected = panel.masks[(*key,'full')][0]
            frame = panel.frame[selected]
            local = {k:v[selected] for k,v in info.items()}
            partitions = list(groups(local))
            losses = {}
            for name,errors in models.items():
                e = errors[h][:,selected]
                seed = losses[name] = np.mean(e**2,axis=2).T
                stats = force_residuals.components(e, panel.ref[selected], external[h][selected])
                stats = np.column_stack((stats, np.maximum(stats[:,0]-stats[:,5],0)))
                outputs['groups'].extend(breakdown(mask,name,frame,stats,seed,partitions))
                outputs['controls'].extend(controlled(mask,name,frame,local,seed,stats[:,5]/3))
                for row in concentration(mask,name,panel,frame,local,stats,seed):
                    outputs['outliers' if 'rank' in row else 'concentration'].append(row)
            outputs['contrasts'].extend(contrasts(mask,frame,losses))
    # Keep every named chemistry in the cache; publish only strata with
    # enough formulas to interpret. Non-chemistry partitions remain complete.
    outputs['summary'] = [r for r in outputs['groups']
                          if r['field'] not in ('pair','species') or r['formulas'] >= 10]
    args.out.mkdir()
    hashes = {}
    for name,table in outputs.items():
        path = args.out/f'attribution_{name}.csv'
        dev.be.write_csv(path, table)
        hashes[path.name] = dev.sha256(path)
    files = ('e24_development.json','e100_development.json','angular_development.json','integrity.json',
             'pretrain_e100_influence.csv','angular_e24_influence.csv','train_gap_e100.csv','train_gap_e100_short.csv')
    dev.save(args.out/'attribution.json', dict(host=platform.node(), numpy=np.__version__, ase=ase.__version__,
             script=dev.sha256(Path(__file__)), inputs={f:dev.sha256(DOCS/f) for f in files},
             masks=dev.be.TABLES['long120_blind.csv'], train_gap=GAP, reference=PLAN['reference'],
             outputs=hashes, validation=internal))


if __name__ == '__main__':
    main()
