#!/usr/bin/env python3
"""Append-only TRAIN coverage experiment. Example (Linux, prepare_million.py stack):

  python prepare_targeted.py --cache-root CACHE --million MILLION --outdir FRESH

MILLION is the trusted, complete prepare_million.py output including tmp/.
Only FRESH/{matpes,omat24}.xyz are new frames. Concatenate after the respective
pinned million XYZs; do not interleave or replace. Only upstream TRAIN labels:
Kaplan et al., arXiv:2503.04070 (PBE v2025.3) and Barroso-Luque et al.,
arXiv:2410.12771 (241018 subsampled). No evaluation labels drive the draw.
"""

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_million as baseline

TARGET = 32768
LEDGERS = {
    'matpes': '10a519a43be7671f3f3cdd97be7b768d2fb7009ee9c4482749152d35a91e8e0a',
    'omat24': 'df68b307541c944978f5008739ef374c5a28a3db4bbdfea3236aeb5632d652a8',
}


def build(root, old, work, dest):
    global s, prep, np, lmdb, boundary
    import numpy as np
    import lmdb

    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'),
                      TMPDIR=str(work), CUDA_VISIBLE_DEVICES='')
    os.chdir(old)
    sys.path.insert(0, str(baseline.RECIPE))
    # Reuse the million helpers in their own working directory and module namespace.
    import boundary
    import prepare as prep
    import targeted_scan as s

    src = json.loads(baseline.load('million_sources.json', baseline.SOURCE_SHA256))
    for path, digest in src['inputs'].items():
        baseline.require_hash(root / path, digest)
    baseline.require_hash(s.mat, src['matpes']['sha256'])
    index = src['omat24']
    shards = csv.DictReader(baseline.load(index['member_index'], index['index_sha256']).splitlines())
    seen = set()
    for row in shards:
        name = row.pop('shard')
        assert row['split'] == 'train' and '/241018/omat/train/' in row['url']
        assert all(str(s.sources[name][k]) == val for k, val in row.items())
        assert s.sources[name]['calc_id'] == row['member'].split('/')[0]
        seen.add(name)
    assert seen == s.sources.keys()
    for head in boundary.heads:
        baseline.require_hash(old / f'{head}.xyz', baseline.PINNED[head])
        baseline.require_hash(old / f'{head}.csv', LEDGERS[head])
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared',
                    Path(__file__).with_name('targeted_contacts.cpp'), '-o', work/'contacts.so'], check=True)
    s.init(old, work)
    s.scan()
    s.prefix()
    release(dest)


def records(path):
    with path.open('rb') as f:
        while f.peek(1):
            yield pickle.load(f)


class Coverage:
    def __init__(self):
        self.count = Counter()
        self.elemental = Counter()
        self.pairs = Counter()

    def add(self, unary_z, detail):
        short, nn, sites, codes = detail
        if unary_z:
            self.elemental[boundary.sym[unary_z]] += 1
        self.count.update(frames=1, elemental=int(bool(unary_z)), pure_N=int(unary_z == 7),
                          nonH_subangstrom_frames=int(bool(short)), nonH_subangstrom_pairs=short,
                          NN_lt_1p2_frames=int(bool(nn)), rare_high_frames=int(bool(sites)),
                          rare_high_endpoints=sites)
        self.pairs.update(codes)

    def summary(self):
        return dict(self.count, elemental_species=len(self.elemental), rare_high_pair_types=len(self.pairs))


def freeze():
    # Rebuild exclusions directly from pinned XYZs. Intersect *all* raw +
    # serialized keys, across both heads, with each proposed geometry.
    held = set()
    panel = set()
    n_eval = 0
    ids, parents, forms = set(), set(), set()
    for name, paths in boundary.evals.items():
        for head, path in zip(boundary.heads, paths, strict=True):
            for frame in boundary.frames(path):
                uid, parent = boundary.identity(frame[1])
                z, cell, pos, *_ = s.decode(frame)
                form = boundary.formula(bytes(sorted(z)))
                ids.add(uid)
                parents.add(parent)
                forms.add(form)
                if (name, head) == ('long120', 'omat24'):
                    panel.add(form)
                held.update(prep.geometry(z, cell, pos)[0])
                n_eval += 1
    assert len(panel) == 3072 and n_eval == 23885
    veto = held.copy()
    prev_parents, prev_forms = set(), set()
    for head in boundary.heads:
        with (s.old / f'{head}.csv').open() as f:
            for row in csv.DictReader(f):
                prev_parents.add(row['parent'])
                prev_forms.add(row['reduced_formula'])
    assert [ids, parents, forms - prev_forms] == list(s.banned)
    assert not (s.base_ids.keys() & ids or prev_parents & parents or panel & prev_forms)
    coverage = {h: Coverage() for h in boundary.heads}
    seen = set()
    for head, rows in records(s.work / 'prefix.pkl'):
        for uid, hashes, unary, detail in rows:
            assert uid not in seen and veto.isdisjoint(hashes)
            seen.add(uid)
            veto.update(hashes)
            coverage[head].add(unary, detail)
    assert seen == s.base_ids.keys()
    print('frozen prefix', {h: c.summary() for h, c in coverage.items()})
    return coverage, veto, prev_parents, prev_forms, (held, panel, n_eval)


def draw(coverage, prev_parents, prev_forms):
    # Sample TRAIN families without replacement before siblings. Round-robin
    # rare pairs, preferring types with few exact positives in the million.
    rng = random.Random('loup-f-targeted-v1')
    prior = coverage['omat24'].pairs + coverage['matpes'].pairs
    special, rare = [], defaultdict(list)
    for shard in records(s.work / 'candidates.pkl'):
        for name, key, pid, form, family, pure, short, nn, sites, codes, peak in shard:
            row = (pid, form, family, name, key)
            if pure or short or nn:
                special.append((0 if pure else 1 if short else 2, row))
            elif codes:
                pair = min(codes, key=lambda x: (prior[x], x))
                rare[pair].append((peak > 35, -min(sites, 3), row))
    rng.shuffle(special)
    special.sort(key=lambda t: (t[0], t[1][0] in prev_parents))
    keys = []
    parents, forms = Counter(), Counter()
    for tier, (pid, form, family, name, key) in special:
        # Pure N has a small, finite pool; keep every admissible observation.
        if form != 'N1' and parents[pid] >= (3, 2, 1)[tier]:
            continue
        keys.append((name, key))
        parents[pid] += 1
        forms[form] += 1
    picks = []
    for pair, pool in sorted(rare.items()):
        rng.shuffle(pool)
        pool.sort(key=lambda t: (t[2][0] in prev_parents, t[2][1] in prev_forms, t[0], t[1]))
        families = Counter()
        for _, _, row in pool:
            family = row[2]
            picks.append((families[family], pair, row))
            families[family] += 1
    picks.sort(key=lambda t: t[0])
    drawn = Counter()
    order = []
    for _, pair, (pid, form, _, name, key) in picks:
        if parents[pid] or forms[form] or drawn[pair] >= 100:
            continue
        parents[pid] += 1
        forms[form] += 1
        order.append((drawn[pair], prior[pair], pair, name, key))
        drawn[pair] += 1
    keys.extend((name, key) for *_, name, key in sorted(order))
    print('OMat24 shortlist', len(keys), 'rare types', len(drawn))
    return keys[:TARGET+2048]


def nitrogen120(r, key):
    # The sole size exception to million_data.prepare.record. Keep its MatPES
    # PBE energy/force/stress, periodic cell and both distance guards unchanged.
    uid, pid = r['matpes_id'], r['mp_id']
    z = bytes([7])*120
    assert r['species'] == ['N']*120 and r['functional'] == 'PBE'
    if not uid or not pid or uid in s.banned[0] or pid in s.banned[1] or 'N1' in s.banned[2]:
        return 'identity'
    c = np.array(r['lattice']).reshape(3, 3)
    p, f, stress = (np.array(r[k]) for k in ('positions', 'forces', 'stress'))
    assert p.shape == f.shape == (120, 3) and stress.shape == (6,)
    if r['pbc'] != [True]*3 or not all(np.isfinite(a).all() for a in (c, p, f, stress, r['energy'])):
        return 'nonfinite_pbc'
    peak = float(np.linalg.norm(f, axis=1).max())
    if abs(r['energy'])/120 > 50 or peak > 150 or np.abs(f).max() > 25:
        return 'labels'
    if np.abs(stress).max()*0.1/160.2176634 > 1:
        return 'stress'
    hashes, dist, _, vol, recip, wrapped = prep.geometry(z, c, p)
    if dist < 0.70 or vol < 2 or recip > 1:
        return 'cell_distance'
    text = prep.serialize(True, r, z, c, wrapped, uid, peak)
    printed = np.array([a.split()[1:4] for a in text.splitlines()[2:]], float)
    ph, dist2, *_ = prep.geometry(z, c, printed)
    if dist2 < .70:
        return 'rounding'
    info = r['provenance']
    return (-1, 'train.parquet', key, uid, pid, 'N1', info['md_ensemble'] or 'static',
            info['md_temperature'], 120, peak, dist, vol, recip, tuple(dict.fromkeys(hashes+ph)), text)


def select(veto, keys):
    prep.slots, prep.donors, prep.original = {}, set(), []
    prep.banned_ids, prep.banned_parents, prep.blocked = s.banned
    prep.vocab = s.vocab
    rows = {h: [] for h in boundary.heads}
    ns = Counter()
    added_ids = set()

    def take(head, row):
        if isinstance(row, str) or row[3] in s.base_ids or row[3] in added_ids:
            return
        if not veto.isdisjoint(row[-2]):
            return
        veto.update(row[-2])
        added_ids.add(row[3])
        rows[head].append(row)

    for key, r in s.matpes_candidates():
        if r['nsites'] == 120 and r['species'] == ['N']*120:
            row = nitrogen120(r, key)
            ns[row if isinstance(row, str) else 'eligible'] += 1
        else:
            row = prep.record(True, r, 'train.parquet', key, -1)
            if isinstance(row, str):
                continue
            z = bytes(boundary.Z[a] for a in r['species'])
            detail = s.contacts(z, r['lattice'], r['positions'], r['forces'])
            if min(z) != max(z) and not any(detail[:3]):
                continue
        take('matpes', row)
    by_shard = defaultdict(list)
    for name, key in keys:
        by_shard[name].append(key)
    results = {}
    for name, subset in by_shard.items():
        with lmdb.open(str(s.raw / name), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
            for key in subset:
                r = s.read(txn.get(str(key).encode()))
                results[name, key] = prep.record(False, r, name, key, -1)
    for key in keys:
        take('omat24', results[key])
        if len(added_ids) == TARGET:
            break
    assert len(added_ids) == TARGET
    print('selected', {h: len(group) for h, group in rows.items()}, ns)
    return rows, ns


def emit(head, rows, out):
    xyz, csv_path = out/f'{head}.xyz', out/f'{head}.csv'
    count = Coverage()
    with xyz.open('wb') as f, csv_path.open('w', newline='') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow('frame shard key uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom reciprocal_max raw_mic_sha256 frame_sha256'.split())
        for i, row in enumerate(rows):
            writer.writerow([i, *row[1:13], row[-2][0].hex(), hashlib.sha256(row[-1]).hexdigest()])
            f.write(row[-1])
    peak = maxstress = atoms = 0
    for r, frame in zip(rows, boundary.frames(xyz), strict=True):
        n, h, lines = frame
        assert n+h+b''.join(lines) == r[-1] and boundary.identity(h) == r[3:5]
        z, cell, p, f, e, stress = s.decode(frame)
        assert len(z) == r[8] and boundary.formula(bytes(sorted(z))) == r[5]
        assert all(r[j] not in s.banned[j-3] for j in (3, 4, 5))
        hashes, d, heavy, vol, recip, _ = prep.geometry(z, cell, p)
        assert set(hashes).issubset(r[-2]) and abs(d-r[10]) < 2e-8
        assert recip <= 1 and s.vocab.issuperset(z)
        force = float(np.linalg.norm(f, axis=1).max())
        assert abs(force-r[9]) < 1e-8
        if head == 'matpes':
            assert 2 <= len(z) <= 64 or z == bytes([7])*120
            assert d >= .70 and vol >= 2 and np.abs(f).max() <= 25 and abs(e)/len(z) <= 50
            assert len(stress) == 6 and np.abs(stress).max() <= 1 and b'functional=PBE split=train' in h
        else:
            assert 2 <= len(z) <= 64 and d >= .75 and 3 <= vol <= 120 and force <= 50
            assert -30 <= e/len(z) <= 5 and len(stress) == 9 and np.abs(stress).max() <= 2
            assert np.array_equal(stress.reshape(3, 3), stress.reshape(3, 3).T)
            assert s.sources[r[1]]['split'] == 'train'
        detail = s.contacts(z, cell, p, f)
        assert (heavy < 1) == bool(detail[0])
        assert min(z) == max(z) or any(detail[:3])
        count.add(z[0] if min(z) == max(z) else 0, detail)
        peak = max(peak, force)
        maxstress = max(maxstress, float(np.abs(stress).max()))
        atoms += len(z)
    combined = hashlib.sha256()
    for path in (s.old/xyz.name, xyz):
        with path.open('rb') as f:
            while block := f.read(1 << 20):
                combined.update(block)
    info = dict(prefix_xyz_sha256=baseline.PINNED[head], prefix_csv_sha256=LEDGERS[head],
                extra_xyz_sha256=s.sha(xyz), extra_csv_sha256=s.sha(csv_path),
                concatenated_xyz_sha256=combined.hexdigest(), extra_bytes=xyz.stat().st_size,
                extra_atoms=atoms, max_force_eVA=peak, max_abs_stress_eVA3=maxstress,
                min_distance_A=min(r[10] for r in rows), extra_parents=len({r[4] for r in rows}),
                extra_pure_N_parents=len({r[4] for r in rows if r[5] == 'N1'}),
                extra_formulas=len({r[5] for r in rows}))
    return info, count


def release(dest):
    before, veto, parents, forms, (held, panel, n_eval) = freeze()
    rows, ns = select(veto, draw(before, parents, forms))
    extra = [r for group in rows.values() for r in group]
    overlap = dict(uid_overlap=sum(r[3] in s.banned[0] for r in extra),
                   parent_overlap=sum(r[4] in s.banned[1] for r in extra),
                   previously_unseen_formula_overlap=sum(r[5] in s.banned[2] for r in extra),
                   geometry_overlap=sum(not held.isdisjoint(r[-2]) for r in extra))
    novel = len(panel - {r[5] for r in extra})
    assert not any(overlap.values()) and novel == len(panel)
    out = s.work / 'publish'
    out.mkdir()
    summary = dict(source_manifest='million_sources.json', source_sha256=baseline.SOURCE_SHA256,
                   omat24_search=json.loads((s.work/'candidate_counts.json').read_text()),
                   matpes_pure_N_120=ns, frozen_evaluation_frames=n_eval, **overlap,
                   long120_omat24_still_novel_formulas=novel,
                   rare_support='Fewer than 100 co-occurrences in first 131072 OMat24 frames; both heads measured against that fixed matrix. Non-H MIC <1 A or <=0.8 summed ASE radii; at least one endpoint >=5 eV/A. Count high endpoints once per frame.')
    joint = {group: Coverage() for group in ('before', 'extra', 'after')}
    for head, group in rows.items():
        info, extra = emit(head, group, out)
        prev = before[head]
        total = Coverage()
        total.count = prev.count + extra.count
        total.elemental = prev.elemental + extra.elemental
        total.pairs = prev.pairs + extra.pairs
        for aggregate, part in zip(joint.values(), (prev, extra, total), strict=True):
            aggregate.count.update(part.count)
            aggregate.elemental.update(part.elemental)
            aggregate.pairs.update(part.pairs)
        summary[head] = dict(info, before=prev.summary(), extra=extra.summary(), after=total.summary(),
                             extra_elemental=extra.elemental, new_parents=len({r[4] for r in group} - parents),
                             new_formulas=len({r[5] for r in group} - forms))
        print(head, extra.summary(), info)
    summary['joint'] = {name: counts.summary() for name, counts in joint.items()}
    (out/'targeted_audit.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    for path in out.iterdir():
        path.chmod(0o444)
    out.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-root', 'million', 'outdir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled')
    os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    root = args.cache_root.resolve(strict=True)
    old = args.million.resolve(strict=True)
    dest = args.outdir.resolve()
    if dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Choose a fresh output directory outside the repository')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Keep the loaded contacts.so in a child. On NFS an open shared object
    # leaves a .nfs file that prevents temporary directory removal.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        worker = get_context('fork').Process(target=build, args=(root, old, Path(tmp), dest))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)


if __name__ == '__main__':
    main()
