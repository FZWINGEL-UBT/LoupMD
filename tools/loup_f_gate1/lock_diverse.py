#!/usr/bin/env python3
"""Freeze new periodic OMat24 evaluation identities BEFORE reading DFT labels.

Barroso-Luque et al., arXiv:2410.12771 §§2.2,2.4 (CC BY 4.0), 241018 TRAIN
and 251210 TRAIN (secondary only). NOT an official test split. Never train on
the quarantined source shards or reserved IDs. Example using the prepare_million.py stack:

  python lock_diverse.py lock --cache-root CACHE --data DATA --outdir LOCK
  # Record the printed SHA256 separately. No label decoding in `lock`.
  python lock_diverse.py release --cache-root CACHE --data DATA --locked LOCK \
      --expect SHA256 --outdir LABELS

CACHE is the original workstation recipe tree. DATA contains official/ (the
five TRAIN members from prepare_diverse.py), diverse65/, probe/ (the five
initial 241018 probes; exclusion only), and independent/fresh/ (complete LMDB
members in the bounded URL ranges below). No archives from validation or test.

All cohorts have new reduced formulas and AGM parents. 'strict' also excludes
known AFLOW stems and all anonymous stoichiometries with missing history labels.
'conditional' excludes known stems only; global prototype novelty is UNKNOWN.
'seen' requires an exact TRAIN stem. 'screened_strict' is a separate secondary
reserve only: its eligible source rows underwent 251210 TRAIN label screening
in prepare_diverse. Never pool tiers. Stem identity is the upstream
parent_prototype_label before ':', not geometric equivalence.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_diverse as diverse
import prepare_million as baseline

BASE = 'https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/'
SEED = 'loup-f-independent-241018-v1:'
TIERS = ('strict', 'conditional', 'seen', 'screened_strict')
# SHA256 over sorted lines '<member_sha256>  <relative_posix_path>\n'.
FRESH = 'af71fbb4047fae0e4a8b2834c04e1e3e209548b3cc37632eba3f86a917b30f70'
PROBE = 'd6085333aed5a664903f6c0fe1cab4597a0c4f0cbafd42f43394d544c087a62b'
# Archive bytes are zero-based, inclusive. Only complete regular files,
# excluding locks, the previously inspected probes and <=1 MiB members.
MEMBERS = {
    'aimd-from-PBE-1000-npt': (82, 83, 477),
    'aimd-from-PBE-1000-nvt': (387, 405),
    'aimd-from-PBE-3000-npt': (1, 10, 100),
    'aimd-from-PBE-3000-nvt': (225, 226),
    'rattled-relax': (224, 243, 244, 245, 246, 422, 423),
    'rattled-300': (82, 372, 390, 391, 426, 427, 428),
    'rattled-500': (0, 1, 10, 224, 225, 242, 243),
    'rattled-1000': (0, 1, 243),
}
PROBES = ('aimd-from-PBE-1000-npt/db_81.aselmdb', 'aimd-from-PBE-1000-nvt/db_404.aselmdb',
          'aimd-from-PBE-3000-npt/db_0.aselmdb', 'aimd-from-PBE-3000-nvt/db_224.aselmdb',
          'rattled-relax/db_242.aselmdb')


def files(root, paths, expected):
    pins = {name: census.sha(root/name) for name in sorted(paths)}
    digest = hashlib.sha256(''.join(f'{h}  {name}\n' for name, h in pins.items()).encode()).hexdigest()
    if digest != expected:
        raise ValueError(f'Unexpected set of source bytes under {root}')
    return pins


# ASE LMDB rows interleave coordinates, metadata, E/F/stress and corrected
# labels in a single compressed JSON object. Decompress bytes, but parse only
# explicitly allowed fields, never the entire JSON object before the lock.
META = {name: re.compile(rb'"'+name.encode()+rb'"\s*:\s*"([^"\\]*)"') for name in
        ('sid', 'parent_id', 'parent_prototype_label', 'task_type', 'calc_id')}
ARRAY = {name: re.compile(rb'"'+name.encode()+rb'"\s*:\s*(?:\{\s*"__ndarray__"\s*:\s*)?(\[(?:[^\[\]]|\[[^\[\]]*\])*\])')
         for name in ('numbers', 'pbc', 'positions', 'cell')}


def field(blob, name):
    return META[name].search(blob)[1].decode()


def array(blob, name):
    values = json.loads(ARRAY[name].search(blob)[1])
    if len(values) == 3 and isinstance(values[1], str):
        return values[2]  # 251210 ASE ndarray: shape, type, flattened values
    return values


def database(path):
    return census.lmdb.open(str(path), subdir=False, readonly=True, lock=False)


def screened(item):
    # Exclude whole AGM roots even if the trajectory step or ensemble differs.
    # Retain globally certifiable 251210 leftovers for a *separate* diagnostic.
    path, member = item
    ids, rows, counts = set(), [], Counter()
    with database(path) as env, env.begin() as txn:
        for k, b in txn.cursor():
            if not k.isdigit():
                continue
            blob = zlib.decompress(b)
            sid = field(blob, 'sid')
            parent = sid.split('_', 1)[0]
            ids.add(parent)
            if member and parent not in history.parents:
                label = META['parent_prototype_label'].search(blob)
                stem = label[1].decode().split(':')[0] if label else ''
                shape = hist.stem_shape(stem)
                if (shape and stem not in history.stems and shape not in history.unknown_mp
                        and shape not in history.unknown_other):
                    row = inspect(member, k, b, counts, blob)
                    if isinstance(row, dict):
                        rows.append(row)
    return ids, rows


def inspect(member, key, compressed, counts, blob=None):
    secondary = member.startswith('train/')
    source = member.split('/')[int(secondary)]
    if blob is None:
        blob = zlib.decompress(compressed)
    sid = field(blob, 'sid')
    parent = sid.split('_', 1)[0]
    assert re.fullmatch('agm[0-9]+', parent) and field(blob, 'calc_id') == source
    if parent in history.parents:
        return 'prior_parent'
    if not secondary and parent in exposed:
        return 'prior_screen_or_probe_parent'
    assert sid.startswith(field(blob, 'parent_id')+'_') and f'_{source}_' in sid
    task = field(blob, 'task_type')
    if source in diverse.SOURCES:
        expected = 'Structure Optimization' if source == 'rattled-relax' else 'Molecular Dynamics'
        if task != expected:
            return 'nontrajectory'
        trajectory, step = sid.rsplit('_', 1)
        assert step.isdecimal()
    else:
        assert task == 'Static'
        trajectory, step = sid, ''
    z = bytes(array(blob, 'numbers'))
    if not 2 <= len(z) <= 128 or not history.vocab.issuperset(z):
        return 'size_or_vocabulary'
    formula = boundary.formula(bytes(sorted(z)))
    if formula in history.formulas:
        return 'prior_formula'
    label = META['parent_prototype_label'].search(blob)
    stem = label[1].decode().split(':')[0] if label else ''
    shape = hist.shape(formula)
    if not stem or hist.stem_shape(stem) != shape:
        return 'missing_or_inconsistent_stem'
    if stem in history.train_stems:
        tier = 'seen'
    elif stem in history.stems:
        return 'prior_eval_only_stem'
    elif shape in history.unknown_mp or shape in history.unknown_other:
        tier = 'conditional'
    else:
        tier = 'strict'
    if secondary:
        assert tier == 'strict'
        tier = 'screened_strict'
    # No force, energy, stress, convergence or contact-tail filter. Geometry
    # safeguards match the earlier periodic evaluation, not TRAIN label cuts.
    c = np.array(array(blob, 'cell'), float).reshape(3, 3)
    p = np.array(array(blob, 'positions'), float).reshape(len(z), 3)
    if (array(blob, 'pbc') != [True]*3 or not np.isfinite(p).all() or not np.isfinite(c).all()
            or not 3*len(z) <= abs(np.linalg.det(c)) <= 120*len(z)
            or np.linalg.norm(np.linalg.inv(c), axis=0).max() > 1):
        return 'cell'
    hashes, d, *_ = prep.geometry(z, c, p)
    if d < .75:
        return 'min_distance'
    counts['eligible_'+tier] += 1
    return dict(tier=tier, source=source, member=member, key=int(key), uid=sid, parent=parent,
                trajectory=trajectory, step=step, task=task, reduced_formula=formula, prototype_stem=stem,
                unknown_mp_shape=int(shape in history.unknown_mp), unknown_other_shape=int(shape in history.unknown_other),
                sites=len(z), min_A=d, raw_mic_sha256=hashes[0].hex(),
                raw_row_sha256=hashlib.sha256(compressed).hexdigest(),
                rank=hashlib.sha256((SEED+sid).encode()).hexdigest())


def scan(member):
    counts, best = Counter(), {}
    with database(fresh/member) as env, env.begin() as txn:
        for k, b in txn.cursor():
            if not k.isdigit():
                continue
            counts['raw'] += 1
            row = inspect(member, k, b, counts)
            if isinstance(row, str):
                counts[row] += 1
                continue
            # Bound memory for long trajectories, without favoring early steps.
            pid = row['parent']
            if pid not in best or row['rank'] < best[pid]['rank']:
                best[pid] = row
    return counts, list(best.values())


def choose(rows, audit):
    selected, parents, forms, novel = [], set(), set(), set()
    audit['tiers'] = {}
    for tier in TIERS:
        group = [r for r in rows if r['tier'] == tier]
        stems, counts = Counter(), Counter()
        for r in sorted(group, key=lambda a: a['rank']):
            source, pid, form, stem = (r[k] for k in ('source', 'parent', 'reduced_formula', 'prototype_stem'))
            if pid in parents or form in forms or counts[source] >= 256 or stems[stem] >= (8 if tier == 'seen' else 1):
                continue
            if stem in novel:
                continue
            assert pid not in history.parents and form not in history.formulas
            assert (tier == 'screened_strict') == r['member'].startswith('train/')
            assert tier == 'screened_strict' or pid not in exposed
            assert (stem in history.train_stems) if tier == 'seen' else (stem not in history.stems)
            if tier in ('strict', 'screened_strict'):
                assert not r['unknown_mp_shape'] and not r['unknown_other_shape']
            if tier != 'seen':
                novel.add(stem)
            r['frame'] = sum(counts.values())
            selected.append(r)
            parents.add(pid)
            forms.add(form)
            stems[stem] += 1
            counts[source] += 1
        audit['tiers'][tier] = dict(eligible_parents=len({r['parent'] for r in group}),
                                    eligible_stems=len({r['prototype_stem'] for r in group}),
                                    selected_by_source=counts, frames=sum(counts.values()), stems=len(stems))
    assert selected and len(parents) == len(forms) == len(selected) == len({r['raw_mic_sha256'] for r in selected})
    return selected


def lock(root, data, out):
    global exposed, history
    members = files(fresh, [f'{s}/db_{i}.aselmdb' for s in MEMBERS for i in MEMBERS[s]], FRESH)
    probes = files(data/'probe', PROBES, PROBE)
    history = hist.History()
    old = history.freeze(root, Path.cwd(), root/'loup-f-tensor/data/extra', root/'loup-f-radial-data/extra', data/'diverse65')
    print('historical exclusions', old, flush=True)
    prior = [(data/'probe'/name, None) for name in probes]
    secondary = {}
    for source, (_, digest) in diverse.SOURCES.items():
        path = data/'official'/diverse.member(source)
        baseline.require_hash(path, digest)
        prior.append((path, diverse.member(source)))
        secondary[diverse.member(source)] = digest
    exposed, pool_rows = set(), []
    with get_context('fork').Pool(8) as pool:
        for batch, reserve in pool.imap(screened, prior):
            exposed.update(batch)
            pool_rows.extend(reserve)
    audit = dict(history=old, seed=SEED, split='train', quarantined_members=members, probe_members=probes,
                 prior_screen_archive=diverse.ARCHIVE_SHA256, prior_screen_or_probe_parents=len(exposed),
                 screened_strict_only=dict(url=diverse.URL, members=secondary,
                                           warning='Previously TRAIN label-screened. Secondary only; never combine with untouched tiers.'),
                 archives={s: dict(url=BASE+s+'.tar.gz', compressed_bytes=[0, 251658239 if s in diverse.SOURCES else 184549375]) for s in MEMBERS},
                 rule='New AGM parent and reduced formula globally. Exact parent stem before colon. Strict additionally excludes every anonymous shape with missing history annotation. Conditional is not evidence of global novelty. Seen requires a TRAIN stem.',
                 selection='Lowest seeded SHA256 of SID per parent, then per formula and stem, max 256/source/tier; max 1/stem for novel tiers, 8 for seen. No labels used.',
                 scripts={p.name: census.sha(p) for p in (Path(__file__), Path(hist.__file__))}, screen={})
    with get_context('fork').Pool(12) as pool:
        for name, (counts, rows) in zip(members, pool.imap(scan, members), strict=True):
            audit['screen'][name] = counts
            pool_rows.extend(rows)
    selected = choose(pool_rows, audit)
    ids = out/'records.csv'
    with ids.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(selected[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(selected)
    audit['records_sha256'] = census.sha(ids)
    manifest = out/'lock.json'
    manifest.write_text(json.dumps(audit, sort_keys=True, indent=2)+'\n')
    print(audit['tiers'], flush=True)
    print('lock.json SHA256', census.sha(manifest), flush=True)


def release(locked, expected, out):
    # Only an externally recorded lock digest opens the label path. Abort the
    # entire release on disagreement; never replace or drop a difficult frame.
    baseline.require_hash(locked/'lock.json', expected)
    audit = json.loads((locked/'lock.json').read_text())
    baseline.require_hash(locked/'records.csv', audit['records_sha256'])
    members = files(fresh, [f'{s}/db_{i}.aselmdb' for s in MEMBERS for i in MEMBERS[s]], FRESH)
    assert members == audit['quarantined_members']
    with (locked/'records.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    frames = {}
    for member, group in groupby(sorted(rows, key=lambda r: r['member']), key=lambda r: r['member']):
        if member in members:
            path = fresh/member
        else:
            assert member in {diverse.member(s) for s in diverse.SOURCES}
            path = fresh.parents[1]/'official'/member
            baseline.require_hash(path, diverse.SOURCES[member.split('/')[1]][1])
        with database(path) as env, env.begin() as txn:
            for row in group:
                b = txn.get(row['key'].encode())
                assert hashlib.sha256(b).hexdigest() == row['raw_row_sha256']
                r = census.read(b)
                d = r['data']
                assert d['sid'] == row['uid'] and d['parent_id'].split('_')[0] == row['parent']
                assert d['calc_id'] == row['source'] and d['parent_prototype_label'].split(':')[0] == row['prototype_stem']
                if row['tier'] == 'screened_strict':
                    n = int(row['sites'])
                    for name, dims, dtype in (('numbers', [n], 'int64'), ('pbc', [3], 'bool'),
                                              ('cell', [3, 3], 'float64'), ('positions', [n, 3], 'float64'),
                                              ('forces', [n, 3], 'float64'), ('stress', [6], 'float64')):
                        r[name] = np.asarray(diverse.array(r, name, dims, dtype)).reshape(dims).tolist()
                z, c, p = bytes(r['numbers']), np.asarray(r['cell'], float).reshape(3, 3), np.asarray(r['positions'], float)
                assert boundary.formula(bytes(sorted(z))) == row['reduced_formula'] and r['pbc'] == [True]*3
                keys, _, _, _, _, wrapped = prep.geometry(z, c, p)
                assert keys[0].hex() == row['raw_mic_sha256']
                # Unit weight for every evaluation frame, regardless of force.
                text = prep.serialize(False, r, z, c, wrapped, d['sid'], 0.)
                n, h, *lines = text.splitlines()
                zz, cc, pos, f, e, s = prep.decode((n, h, lines))
                assert z == zz and np.array_equal(c, cc) and e == r['energy'] and np.array_equal(f, r['forces'])
                xx, yy, zz_s, yz, xz, xy = r['stress']
                assert np.array_equal(s, [xx, xy, xz, xy, yy, yz, xz, yz, zz_s])
                shift = (pos-p) @ np.linalg.inv(c)
                assert np.abs((shift-np.rint(shift)) @ c).max() < 1e-10
                frames[row['tier'], int(row['frame'])] = text
    assert len(frames) == len(rows)
    output = dict(lock_sha256=expected, records_sha256=audit['records_sha256'], panels={})
    for tier in TIERS:
        n = audit['tiers'][tier]['frames']
        if n:
            path = out/f'{tier}.xyz'
            with path.open('wb') as fp:
                for i in range(n):
                    fp.write(frames.pop((tier, i)))
            output['panels'][tier] = dict(frames=n, sha256=census.sha(path))
    assert not frames
    (out/'release.json').write_text(json.dumps(output, sort_keys=True, indent=2)+'\n')
    print(output)


def main():
    global fresh, boundary, census, prep, hist, np
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('lock', 'release'))
    for arg in ('cache-root', 'data', 'outdir', 'locked'):
        parser.add_argument('--'+arg, type=Path, required=arg != 'locked')
    parser.add_argument('--expect')
    args = parser.parse_args()
    if not __debug__ or (args.stage == 'release' and not (args.locked and args.expect)):
        parser.error('Enable assertions. Release requires --locked and --expect.')
    root, data = args.cache_root.resolve(strict=True), args.data.resolve(strict=True)
    dest = args.outdir.resolve()
    if dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Choose a fresh output directory outside the repository')
    locked = args.locked.resolve(strict=True) if args.locked else None
    fresh = data/'independent/fresh'
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(fresh), CUDA_VISIBLE_DEVICES='',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    os.chdir(root/'loup-f-million/data')
    sys.path.insert(0, str(baseline.RECIPE))
    import numpy as np
    import boundary
    import census
    import prepare as prep
    import holdout_history as hist

    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'publish'
        out.mkdir()
        if args.stage == 'lock':
            lock(root, data, out)
        else:
            release(locked, args.expect, out)
        for path in out.iterdir():
            path.chmod(0o444)
        out.rename(dest)


if __name__ == '__main__':
    main()
