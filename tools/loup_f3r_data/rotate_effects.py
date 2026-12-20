# SPDX-License-Identifier: GPL-2.0-only
"""Paired long120 effects for the architecture × rotation and horizon × rotation studies."""

import numpy as np

from freeze import HEADS, MASKS, PLAN, require

ARMS = ('RF', 'RT', 'BF', 'BT')
SEEDS = (42, 43, 44)


def contrasts(names):
    """Columns are base/rotation in the first block, then base/rotation in the second."""
    if len(names) == 2:  # H72 common-time sensitivity only
        return {f'{names[1]}-{names[0]}': (-1, 1)}
    a, b, c, d = names
    effects = {f'{d}-{b}': (0,-1,0,1), f'{c}-{a}': (-1,0,1,0),
               f'{b}-{a}': (-1,1,0,0), f'{d}-{c}': (0,0,-1,1), 'interaction': (1,-1,-1,1)}
    if tuple(names) != ARMS:
        effects[f'{d}-{a}'] = (-1,0,0,1)  # rotating H72 vs base E24
    return effects


def force(panel, key, errors, effects, *, seed_count=len(SEEDS)):
    """Like Gate 1 paired_screen.paired, but keep the same draws across a double difference."""
    mask, counts = panel.masks[key]
    ids, index = np.unique(panel.frame[mask],return_inverse=True)
    formulas = [panel.rows[i]['reduced_formula'] for i in ids]
    require(len(set(formulas)) == len(ids) == counts[0] and all(formulas), 'Expected one frame per formula')
    order = np.argsort(formulas)
    columns = [3*np.bincount(index)]
    seeds = []
    for fits in errors.values():
        x = np.stack([e[key[0]][mask] for e in fits])
        require(len(fits)==seed_count and x.shape[1:]==(counts[1],3), 'Incomplete paired coverage')
        sse, sae = (x*x).sum(axis=2), np.abs(x).sum(axis=2)
        seeds.append(np.column_stack((np.sqrt(sse.mean(axis=1)/3),sae.mean(axis=1)/3))*1000)
        columns.extend(np.bincount(index,v.mean(axis=0)) for v in (sse,sae))
    table = np.column_stack(columns)[order]
    # Formula resampling, not independent site, fit or mask resampling. Use the same
    # 2,000 replicates and lexicographic formula order as paired_screen.paired.
    rng = np.random.default_rng(20261217)
    boot = np.empty((2001,table.shape[1]))
    boot[0] = table.sum(axis=0)
    for i in range(1,len(boot),50):
        boot[i:i+50] = table[rng.integers(len(table),size=(50,len(table)))].sum(axis=1)
    rmse = 1000*np.sqrt(boot[:,1::2]/boot[:,:1])
    mae = 1000*boot[:,2::2]/boot[:,:1]
    other = boot[0] - table
    omit = 1000*np.sqrt(other[:,1::2]/other[:,:1])
    seeds = np.stack(seeds)
    def estimate(weights):
        def interval(values):
            v = values @ weights
            return [v[0],*np.percentile(v[1:],(2.5,97.5))]
        dr, dm = interval(rmse), interval(mae)
        left = omit @ weights
        influential = order[np.argmax(abs(left-dr[0]))]
        return dict(rmse=dr,mae=dm,per_seed=np.einsum('a,asm->sm',weights,seeds).tolist(),
                    omit_range=[left.min(),left.max()],most_influential=formulas[influential])
    return dict(formulas=len(ids),sites=counts[1],elements=counts[2],
                pooled={k:[rmse[0,i],mae[0,i]] for i,k in enumerate(errors)},
                per_seed=dict(zip(errors,seeds.tolist())),
                effects={name:estimate(w) for name,w in effects.items()})


def analyze(data, groups, errors, heads, detailed=True):
    require(tuple(errors)==tuple(heads), 'Unpaired full heads')
    effects = contrasts(tuple(errors))
    def group(fields, kind):
        return force(data[fields[0]],(*fields,kind),errors,effects)
    result = dict(force={k:group(f,'full') for k,f in MASKS.items()})
    if detailed:
        result['retained'] = {k:group(f,'retained') for k,f in MASKS.items() if k!='low'}
        result['low'] = {k:group(MASKS['low'],k) for k in groups['low']}
    # Native full-head E/F/S are RMSEs on identical references. Pool squares,
    # not predictions, and never compound per-seed RMSE differences in quadrature.
    metrics = {}
    for h in HEADS:
        for field in 'EFS':
            v = np.array([[r[h][field] for r in runs] for runs in heads.values()])
            require(v.shape==(len(heads),len(SEEDS)) and np.isfinite(v).all(), 'Bad head or incomplete fits')
            pooled = np.sqrt(np.mean(v*v,axis=1))
            metrics[h+'_'+field] = dict(pooled=dict(zip(heads,pooled)),
                effects={k:dict(pooled=w@pooled,per_seed=(w@v).tolist()) for k,w in effects.items()})
    result['heads'] = metrics
    return result


def decisions(final, timed):
    """Symmetric E24 numeric checks. A research or physics endorsement is never automatic."""
    primary = 'BT-RT'
    def evaluate(sign):
        def change(scores, mask):
            return sign*scores[mask]['effects'][primary]['rmse'][0]
        force = final['force']
        limits = PLAN['primary_delta_max_meV_A']
        margins = {k:bool(change(force,k)<=limit) for k,limit in limits.items()}
        exclusions = []
        for k in ('general','rare'):
            row = force[k]['effects'][primary]
            if sign*row['rmse'][2 if sign==1 else 1]>=0:
                exclusions.append(f'{k}:unresolved')
            if sum(sign*r[0]<0 for r in row['per_seed'])<2:
                exclusions.append(f'{k}:seed')
            if change(timed['force'],k)>0:
                exclusions.append(f'{k}:common_time')
            if change(final['retained'],k)>0:
                exclusions.append(f'{k}:retained')
        low = force['low']['effects'][primary]
        if sum(sign*r[0]<=0 for r in low['per_seed'])<2:
            exclusions.append('low:seed')
        if sign*low['mae'][0]>0:
            exclusions.append('low:MAE')
        for k in ('low','validation_low'):
            if change(force,k)>0:
                exclusions.append(k+':RMSE')
        for field,v in final['heads'].items():
            if field[-1] in 'ES' and all(sign*x>0 for x in v['effects'][primary]['per_seed']):
                exclusions.append(field+':all_seeds')
        return dict(margins=margins,low_strict=bool(change(force,'low')<0),veto=exclusions,
                    numeric=bool(all(margins.values()) and not exclusions))
    result = {'B':evaluate(1),'R':evaluate(-1)}
    result['diagnostic'] = 'R' if result['R']['numeric'] else 'B'
    return result
