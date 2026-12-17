#!/usr/bin/env python3
"""Does teacher disagreement identify *which snapshot* merits DFT supervision?

Run prepare on the retained thermal_pool.py index; predict uses the verified
native MACE-OMAT-0 Medium conversion bank (Batatia et al., arXiv:2206.07697).
Group by parent before sampling time, not by trajectory length. All five
training arms use unchanged OMat24 TRAIN labels (arXiv:2410.12771). The
DFT-error arm is a retrospective upper control, not a cheap acquisition rule.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers

POOL = '6d15241308bf868038efa89d96284742d3d5553533fb07deb192be3c8184e650'
BANK = '5a35985c2800e6c4e000d51c108c1bdbb8a8933d28eb7d7cc2a4d000715b15a3'
TEACHER = 'd4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a'
STUDENT = '98160723342641e4e11e9c32051e4b1c6bced3eef8a4adfcfdc303e5b0bbd849'
PARENTS, QUERIES, TAKE = 1024, 8, 2
RESERVE = 512


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while data := f.read(1 << 20):
            h.update(data)
    return h.hexdigest()


def require(path, pin):
    if digest(path) != pin:
        raise ValueError(f'wrong input: {path}')
    return path


def bank(root):
    folder = root/'loup-f-throughput/references/bounded/exact5/full-omat0-medium'
    with require(folder/'bundles.jsonl', BANK).open() as f:
        records = list(map(json.loads, f))
    if any((r['index'], r['meta']['model_sha256'], r['meta']['arch'], r['meta']['head']) !=
           (i, TEACHER, 'generic', 'default') for i, r in enumerate(records)):
        raise ValueError('incompatible teacher conversion')
    return folder, [set(r['meta']['Z']) for r in records]


def candidates(index, cohorts, reserve=False):
    def rank(uid):
        return hashlib.sha256(('thermal61:'+uid).encode()).digest()
    with require(index, POOL).open() as f:
        groups = defaultdict(list)
        for r in csv.DictReader(f):
            groups[r['trajectory']].append(r)
    eligible = {}
    for key in sorted(groups, key=rank):
        series = groups[key]
        if len(series) < QUERIES:
            continue
        parent = series[0]['parent']
        if parent in eligible:
            continue
        signature = {(r['parent'], r['reduced_formula'], r['sites']) for r in series}
        if len(signature) != 1 or len({r['step'] for r in series}) != len(series):
            raise ValueError('inconsistent or repeated time step')
        elements = {atomic_numbers[s] for s in re.findall('[A-Z][a-z]?', series[0]['reduced_formula'])}
        cohort = next((i for i, z in enumerate(cohorts) if elements <= z), None)
        if cohort is not None:
            eligible[parent] = cohort, series
    if len(eligible) < PARENTS:
        raise ValueError('insufficient supported parents')
    parents = sorted(eligible, key=rank)
    selected = parents[:PARENTS]
    if reserve:
        # Development only. No acquisition decision or teacher query may see
        # these parents. Also remove shared formulas, not just identical IDs.
        formulas = {eligible[p][1][0]['reduced_formula'] for p in selected}
        selected = [p for p in parents[PARENTS:] if eligible[p][1][0]['reduced_formula'] not in formulas][:RESERVE]
        if len(selected) != RESERVE:
            raise ValueError('insufficient disjoint parents')
    rows = []
    for parent in selected:
        cohort, series = eligible[parent]
        series.sort(key=lambda r: int(r['step']))
        for part in range(QUERIES):
            segment = series[part*len(series)//QUERIES:(part+1)*len(series)//QUERIES]
            r = min(segment, key=lambda x: rank(x['uid']))
            rows.append(dict(r, cohort=cohort))
    print('supported parents', len(eligible), 'sampled', len(selected), 'snapshots', len(rows), flush=True)
    return rows


def reserve(root, raw, index, out):
    prepare(root, raw, index, out, reserve=True)


def serialize(root, raw, rows, manifests):
    import lmdb
    import prepare_million as baseline
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    os.chdir(root/'loup-f-million/data')
    sys.path.insert(0, str(baseline.RECIPE))
    import census
    import prepare as prep
    members = {}
    for source, pin in manifests.items():
        members.update(json.loads(require(raw/source/'members.json', pin).read_text())['members'])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['member']].append(i)
    data = [None]*len(rows)
    for member, ids in groups.items():
        path = require(raw/member, members[member]['sha256'])
        with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
            for i in ids:
                r = rows[i]
                b = txn.get(r['key'].encode())
                if hashlib.sha256(b).hexdigest() != r['raw_row_sha256']:
                    raise ValueError('changed TRAIN row')
                d = census.read(b)
                z, cell = bytes(d['numbers']), np.array(d['cell'], float)
                keys, *_, pos = prep.geometry(z, cell, np.array(d['positions'], float))
                if d['data']['sid'] != r['uid'] or keys[0].hex() != r['raw_mic_sha256'] or len(z) != int(r['sites']):
                    raise ValueError('wrong candidate identity')
                data[i] = prep.serialize(False, d, z, cell, pos, r['uid'], float(r['peak_eVA']))
                r['frame_sha256'] = hashlib.sha256(data[i]).hexdigest()
    return data


def prepare(root, raw, index, out, reserve=False):
    from thermal_pool import MANIFESTS
    _, cohorts = bank(root)
    rows = candidates(index, cohorts, reserve)
    data = serialize(root, raw, rows, MANIFESTS)
    out.mkdir()
    with (out/'pool.xyz').open('xb') as f:
        f.writelines(data)
    with (out/'pool.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    save(out, ['pool.csv', 'pool.xyz'])


def save(folder, names):
    with (folder/'ready.sha256').open('x') as f:
        for name in names:
            f.write(f'{digest(folder/name)}  {name}\n')


def panel(folder, count=PARENTS):
    lines = (folder/'ready.sha256').read_text().splitlines()
    for line, name in zip(lines, ['pool.csv', 'pool.xyz'], strict=True):
        if line[64:] != '  '+name:
            raise ValueError('unexpected candidate file')
        require(folder/name, line[:64])
    with (folder/'pool.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != count*QUERIES:
        raise ValueError('incomplete candidate input')
    return rows


def predict(root, folder, out):
    from ase.io import iread
    refs = root/'loup-f-throughput/references'
    full, cohorts = bank(root)
    require(Path(os.environ['LOUP_LIB']), '078d96e67812258b4c52e1e2b383ce556601ca474052e5c441645113aa2cdf79')
    require(refs/'score_both.py', 'b127a6e16a046477f28e483829b3acca88d64d4cdebe3e7636d9e2f772ff7fda')
    require(full.parent/'compact.py', 'bc20cc45224a84120a1d2f67c95e1d07f5cb500410179b392e5c825262225a49')
    sys.path[:0] = [str(full.parent), str(refs)]
    import compact
    from score_both import DirectFF
    groups = defaultdict(list)
    rows = panel(folder)
    frames = list(iread(folder/'pool.xyz', format='extxyz'))
    for i, (r, a) in enumerate(zip(rows, frames, strict=True)):
        j = int(r['cohort'])
        if a.info['sid'] != r['uid'] or not a.pbc.all() or not set(a.numbers) <= cohorts[j]:
            raise ValueError('cohort mismatch')
        groups[j].append(i)
    # Resume at cohort boundaries; never load two converted models together.
    out.mkdir(exist_ok=True)
    pins = {}
    for j, ids in sorted(groups.items()):
        p = out/f'cohort-{j}.npz'
        key = digest(folder/'ready.sha256')+':'+BANK+':'+str(j)
        if not p.exists():
            forces = []
            with compact.expanded(full, j) as (bundle, sha):
                ff = DirectFF(bundle)
                for i in ids:
                    a = frames[i]
                    engine = ff.engine_for(a, skin=.5)
                    _, f, _ = engine.evaluate(a.positions, a.cell.array, compute_stress=True)
                    if not np.isfinite(f).all() or f.shape != (len(a), 3):
                        raise ValueError(f'invalid teacher forces: {i}')
                    forces.append(f.copy())
                del engine, ff
                gc.collect()
            tmp = p.with_suffix('.partial')
            with tmp.open('wb') as stream:
                np.savez(stream, ids=ids, forces=np.concatenate(forces), key=key, bundle=sha)
            tmp.replace(p)
        with np.load(p, allow_pickle=False) as part:
            if str(part['key']) != key or not np.array_equal(part['ids'], ids):
                raise ValueError('different teacher input or cohort')
        pins[p.name] = digest(p)
        print('cohort', j, 'frames', len(ids), flush=True)
    (out/'teacher.json').write_text(json.dumps(pins, sort_keys=True, indent=2)+'\n')


def labels(folder, rows):
    sizes = np.array([int(r['sites']) for r in rows])
    offsets = np.r_[0, sizes.cumsum()]
    frame = np.repeat(np.arange(len(rows)), sizes)
    local = np.arange(len(frame))-offsets[frame]
    z = np.empty(len(frame), int)
    ref = np.empty((len(frame), 3))
    data = []
    with (folder/'pool.xyz').open('rb') as f:
        for i, r in enumerate(rows):
            lines = [next(f) for _ in range(sizes[i]+2)]
            raw = b''.join(lines)
            if hashlib.sha256(raw).hexdigest() != r['frame_sha256'] or int(lines[0]) != sizes[i]:
                raise ValueError('labels or geometry changed')
            data.append(raw)
            for k, line in enumerate(lines[2:], int(offsets[i])):
                fields = line.split()
                z[k], ref[k] = atomic_numbers[fields[0].decode()], fields[4:7]
        if f.read(1):
            raise ValueError('extra TRAIN rows')
    return frame, local, z, ref, sizes, offsets, data


def select(folder, predictions, out):
    from committee_train import read_forces
    rows = panel(folder)
    frame, local, z, ref, sizes, offsets, data = labels(folder, rows)
    student = np.empty_like(ref)
    if (predictions/'student.sha256').read_text().splitlines() != [STUDENT, digest(predictions/'student.csv'), digest(folder/'pool.xyz')]:
        raise ValueError('unexpected student or input')
    read_forces(predictions/'student.csv', frame, local, z, ref, student)
    teacher = np.full_like(ref, np.nan)
    pins = json.loads((predictions/'teacher.json').read_text())
    for j in {int(r['cohort']) for r in rows}:
        path = predictions/f'cohort-{j}.npz'
        ids = [i for i, r in enumerate(rows) if int(r['cohort']) == j]
        with np.load(require(path, pins[path.name]), allow_pickle=False) as p:
            if str(p['key']) != digest(folder/'ready.sha256')+':'+BANK+':'+str(j) or not np.array_equal(p['ids'], ids):
                raise ValueError('wrong cohort')
            teacher[np.isin(frame, ids)] = p['forces']
    if not np.isfinite(teacher).all():
        raise ValueError('missing teacher prediction')
    def rmse(x):
        return np.sqrt(np.add.reduceat((x*x).sum(axis=1), offsets[:-1])/(3*sizes))
    peak = np.maximum.reduceat(np.linalg.norm(student, axis=1), offsets[:-1])
    disagree = rmse(student-teacher)
    bins = np.searchsorted([.5, 2, 5, 10], peak)
    order = np.arange(len(rows)).reshape(PARENTS, QUERIES)
    rng = np.random.default_rng(20261217)
    def highest(values):
        return np.take_along_axis(order, np.argsort(-values[order], axis=1)[:, :TAKE], axis=1).ravel()
    choices = {'random': rng.permuted(order, axis=1)[:, :TAKE].ravel(), 'peak': highest(peak), 'teacher': highest(disagree)}
    matched = []
    for group, targets in zip(order, choices['teacher'].reshape(PARENTS, TAKE), strict=True):
        queues = defaultdict(list)
        for k in rng.permutation(group):
            queues[bins[k]].append(k)
        matched.extend(queues[bins[k]].pop() for k in targets)
    choices['stratified'] = np.array(matched)
    # Only here use the native DFT force residuals for ranks, and only in the oracle.
    truth = rmse(student-ref)
    choices['oracle'] = highest(truth)
    out.mkdir()
    audit = {'teacher_sha256': TEACHER, 'student_sha256': STUDENT, 'pool_sha256': digest(folder/'pool.xyz'),
             'teacher_predictions_sha256': digest(predictions/'teacher.json'), 'student_predictions_sha256': digest(predictions/'student.csv')}
    names = []
    for arm, ids in choices.items():
        if (len(set(ids)) != TAKE*PARENTS or not np.array_equal(ids//QUERIES, choices['random']//QUERIES)
                or not np.array_equal(sizes[ids], sizes[choices['random']])
                or Counter(rows[k]['parent'] for k in ids) != Counter({rows[g[0]]['parent']: TAKE for g in order})):
            raise ValueError('parent or slot mismatch')
        with (out/f'{arm}.xyz').open('xb') as xyz, (out/f'{arm}.csv').open('x') as index:
            writer = csv.writer(index, lineterminator='\n')
            writer.writerow(['candidate', 'parent', 'uid', 'predicted_peak', 'disagreement', 'student_error', 'frame_sha256'])
            for i in ids:
                xyz.write(data[i])
                writer.writerow([i, rows[i]['parent'], rows[i]['uid'], peak[i], disagree[i], truth[i], rows[i]['frame_sha256']])
        names.extend([f'{arm}.xyz', f'{arm}.csv'])
        audit[arm] = {'atoms': int(sizes[ids].sum()), 'predicted_bins': np.bincount(bins[ids], minlength=5).tolist(),
                      'overlap_teacher': len(set(ids).intersection(choices['teacher'])),
                      'high_force_frames': sum(float(rows[k]['peak_eVA']) >= 5 for k in ids),
                      'frame_RMS_meV_A': 1000*np.sqrt(np.mean(truth[ids]**2))}
        print(arm, audit[arm], flush=True)
    (out/'selection.json').write_text(json.dumps(audit, indent=2, sort_keys=True)+'\n')
    save(out, names+['selection.json'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    for command, args in [(prepare, ['root', 'raw', 'index', 'out']), (reserve, ['root', 'raw', 'index', 'out']),
                          (predict, ['root', 'folder', 'out']),
                          (select, ['folder', 'predictions', 'out'])]:
        sub = commands.add_parser(command.__name__)
        for arg in args:
            sub.add_argument(arg, type=Path)
        sub.set_defaults(func=command)
    ns = vars(parser.parse_args())
    fn = ns.pop('func')
    ns.pop('operation')
    fn(**{key: value.resolve() for key, value in ns.items()})
