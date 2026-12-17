#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Aggregate-only census of cached OMat24 241018 TRAIN LMDBs, never a release.

Barroso-Luque et al., arXiv:2410.12771 §§2.2,2.4 (CC BY 4.0).
Linux CPU, prepare_million.py stack. No downloads, predictions or XYZ output.
Raw members have already been screened: independence here means disjoint
from historical ledgers and indexed pools, not a never-inspected raw label.
"""

import argparse
import csv
import json
import os
import re
import sys
import zlib
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from freeze import PLAN, ROOT, SPEC, million, require
import acquire
from acquire import diverse, lock, thermal
import joint_split
import release_slice
import thermal_shards

GROWTH_OLD = '51b23afd0a31798ba50376eab401807d8d94616c74e157dac62e024af61dcfd4'
LOCK = 'loup-f2-data/independent/locked/lock.json'
STATIC = {f'rattled-{k}-subsampled' for k in (300, 500, 1000)}


def pinned(path, digest):
    million.require_hash(path, digest)
    return path


def ledger(path, digest):
    with pinned(path, digest).open(newline='') as stream:
        yield from csv.DictReader(stream)


class StaticTrain(acquire.Boundary):
    """Only the four signed, active OMat static blocks can authorize reuse."""
    def __init__(self):
        super().__init__()
        self.uids = set()
        self.keys = defaultdict(set)
        self.lineage = {}
        self.sizes = {}

    def add(self, r):
        uid, parent, form = r['uid'], r['parent'], r['reduced_formula']
        require(uid.startswith(parent + '_') and r['shard'] in census.sources, 'unrecognized static identity')
        self.ingest(r)
        self.uids.add(uid)
        self.keys[r['shard']].add(int(r['key']))
        stem = r['family'].partition(':')[0]
        tag = acquire.TAG.match(uid)
        signature = (form, stem, tag[1] if tag else '')
        if self.lineage.setdefault(parent, signature) != signature:
            self.lineage[parent] = None
        # No cross-size augmentation when a repeated cell could be mistaken
        # for a new structure. The strict arm rejects the entire formula.
        n = int(r['sites'])
        if self.sizes.setdefault(form, n) != n:
            self.sizes[form] = None

    def classify(self, parent, form, stem, tag, n):
        if parent in self.parents:
            if self.lineage[parent] != (form, stem, tag):
                return 'inconsistent_train_parent'
            relation = 'same_parent'
        elif form in self.forms:
            relation = 'new_parent_seen_formula'
        elif stem in self.stems or tag in self.tags:
            relation = 'new_parent_and_formula_seen_prototype'
        else:
            return 'independent'
        if form in self.sizes and self.sizes[form] != n:
            return 'ambiguous_train_cell_size'
        return 'augmentation/' + relation


def index_train(root, held):
    purge = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))
    active = StaticTrain()
    for name in ('omat24_million', 'omat24_targeted', 'omat24_radial'):
        block = purge['inputs'][name]
        pin = block['csv']
        for r in ledger(root / pin['path'], pin['sha256']):
            active.add(r)
    # Preserve the pre-purge MatPES shape veto even for augmentation. Neither
    # MatPES nor an alternative/retired OMat arm is evidence of clean reuse.
    for name in ('matpes_million', 'matpes_targeted', 'random', 'stratified'):
        pin = purge['inputs'][name]['csv']
        for r in ledger(root / pin['path'], pin['sha256']):
            held.ingest(r)
    for folder, pin in [(PLAN['growth'], PLAN['docs_sha256']['growth.json']),
                        ('loup-f2-data/growth-release', GROWTH_OLD)]:
        path = root / folder
        manifest = json.loads(pinned(path/'growth.json', pin).read_text())
        for arm in ('random', 'novel'):
            for r in ledger(path/arm/'omat24.csv', manifest[arm]['sha256']['omat24.csv']):
                if folder == PLAN['growth'] and arm == 'random':
                    active.add(r)
                elif r['uid'] not in active.uids:
                    held.ingest(r)
    require(len(active.uids) == sum(map(len, active.keys.values())) == 1638349, 'wrong active static inventory')
    held.shapes.update(active.shapes)
    return active, {boundary.Z[s] for s in purge['vocabulary']}


def protect_history(root, held, active):
    # Preserve the 164-file historical inventory and every million panel.
    # Only skip a whitelisted TRAIN row if also identified in the active set.
    path = root/'loup-f-long120/panel/pool.json'
    text = pinned(path, history.INVENTORY).read_text()
    inputs, _ = json.JSONDecoder().raw_decode(text, re.search(r'"inputs":\s*', text).end())
    files = {v['sha256']: k for k, v in inputs.items() if k.endswith('.xyz')}
    require(len(files) == 164 and thermal.growth.TRAIN.issubset(files.values()), 'historical inventory changed')
    sources = json.loads(million.load('million_sources.json', million.SOURCE_SHA256))
    files.update({pin: name for name, pin in sources['inputs'].items()})
    require(len(files) == 166, 'missing evaluation panel')
    stems = {}
    for group, pin in history.PROTOTYPES.items():
        for row in ledger(root/f'loup-f-{group}/panel/prototypes.csv', pin):
            stem = row['prototype_stem']
            if stem:
                require(stem == row['prototype'].partition(':')[0] and row['head'] == 'omat24', 'bad panel stem')
                held.stems.add(stem)
                stems[row['uid']] = stem
    for pin, name in files.items():
        is_train = name in thermal.growth.TRAIN
        for _, header, lines in boundary.frames(pinned(root/name, pin)):
            uid = header.split(b' sid=')[1].split()[0].decode() if b' sid=' in header else ''
            if is_train and uid in active.uids:
                continue
            parent = uid.partition('_')[0]
            if b' mp_id=' in header:
                parent = header.split(b' mp_id=')[1].split()[0].decode()
            form = boundary.formula(bytes(sorted(boundary.Z[a.split(None, 1)[0].decode()] for a in lines)))
            if parent:
                held.block(parent, form, stems.get(uid, ''), uid)
            else:
                held.forms.add(form)
                held.shapes.add(history.shape(form))
    # Frozen F3R smoke/curve/transfer splits include validation rows taken
    # from TRAIN. They must override the static reuse allow-list above.
    start = json.loads(pinned(SPEC.with_name('screen_start32.json'), release_slice.START).read_text())
    for base, pins in [('', PLAN['smoke_only']), ('loup-f3r-screen/start32/split', start['inputs']),
                       ('loup-f3r-curve/split', joint_split.CURVE), ('loup-f3r-gym/transfer01', joint_split.TRANSFER)]:
        for name, pin in pins.items():
            for raw in joint_split.blocks(pinned(root/base/name, pin)):
                uid, parent, form = joint_split.identity(raw)
                held.block(parent, form, '', uid)
    _, parents, forms, shapes = thermal.growth.exclusions(root)
    held.parents.update(parents, ('mp-1093742', 'mp-23339', 'mp-27852', 'mp-976181'))
    held.forms.update(forms, ('Cu1Fe1Hf2', 'Br1Na1O3', 'Cl2Hg3Te2', 'B1H4Na1'))
    held.shapes.update(shapes, map(history.shape, forms))


def prior_screens(root, held, meta):
    data = root/'loup-f2-data'
    for pool, (_, pin, audit_pin) in acquire.POOLS.items():
        audit = json.loads(pinned(data/pool/'audit.json', audit_pin).read_text())
        require(audit['pool_sha256'] == pin, 'wrong indexed pool')
        for row in ledger(data/pool/'pool.csv', pin):
            held.ingest(row)
    # As in acquire.Boundary.complete, identity fields only. Never open
    # independent/fresh, any quarantined member or independent/labels. Skip
    # even the secondary locked keys in the previously screened 1M members.
    locked = defaultdict(set)
    for name, pin in PLAN['exclusion_only'].items():
        if name.endswith('/records.csv'):
            for row in ledger(root/name, pin):
                locked[row['member']].add(str(row['key']).encode())
    for folder, pins in [('probe', meta['probe_members']), ('official', meta['screened_strict_only']['members'])]:
        for name, pin in pins.items():
            require(name not in meta['quarantined_members'], 'quarantined screen')
            with lock.database(pinned(data/folder/name, pin)) as env, env.begin() as txn:
                for key, raw in txn.cursor():
                    if not key.isdigit() or key in locked[name]:
                        continue
                    b = zlib.decompress(raw)
                    uid = lock.field(b, 'sid')
                    label = lock.META['parent_prototype_label'].search(b)
                    form = boundary.formula(bytes(sorted(lock.array(b, 'numbers'))))
                    held.block(uid.partition('_')[0], form, label[1].decode() if label else '', uid)


def members(root, meta):
    # The longest retained prefix per source includes its shorter prefix;
    # never count the overlapping thermal55 archives twice.
    banned = meta['quarantined_members'] | meta['probe_members']
    digests = set(banned.values())
    for name, info in sorted(census.sources.items()):
        source = info['calc_id']
        require(source in STATIC and info['split'] == 'train' and info['url'] == lock.BASE+source+'.tar.gz'
                and info['member'] not in banned and info['sha256'] not in digests, 'unexpected static member')
        yield census.raw/name, source, info['sha256'], info['rows']
    for folder, pins in [('thermal66', thermal.HOT), ('prefix103', thermal.EXPANDED)]:
        base = root/'loup-f2-data'/folder
        for source, pin in pins.items():
            manifest = json.loads(pinned(base/source/'members.json', pin).read_text())
            require(manifest['url'] == lock.BASE+source+'.tar.gz', 'wrong trajectory archive')
            for name, info in manifest['members'].items():
                require(re.fullmatch(source+r'/db_\d+\.aselmdb', name) and name not in banned
                        and info['sha256'] not in digests, 'unexpected trajectory member')
                yield base/name, source, info['sha256'], None


def candidate(blob, uid, parent, source):
    z = bytes(lock.array(blob, 'numbers'))
    if not 2 <= len(z) <= limit or not vocabulary.issuperset(z):
        return 'size_or_vocabulary'
    form = boundary.formula(bytes(sorted(z)))
    if form in protected.forms:
        return 'protected_formula'
    shape = history.shape(form)
    if shape in protected.shapes:
        return 'unannotated_shape'
    label = lock.META['parent_prototype_label'].search(blob)
    stem = label[1].decode().partition(':')[0] if label else ''
    tag = acquire.TAG.match(uid)
    if not tag or history.stem_shape(stem) != shape:
        return 'unknown_prototype'
    if stem in protected.stems or tag[1] in protected.tags:
        return 'protected_prototype'
    status = train.classify(parent, form, stem, tag[1], len(z))
    if status != 'independent' and not status.startswith('augmentation/'):
        return status
    r = census.orjson.loads(blob)
    d = r['data']
    require(d['calc_id'] == source and uid == d['sid'] and uid.startswith(d['parent_id']+'_')
            and f'_{source}_' in uid and parent == d['parent_id'].partition('_')[0], 'source identity drift')
    if source in STATIC:
        require(d['task_type'] == 'Static', 'unexpected static task')
        trajectory = uid
    else:
        identity = diverse.identify(source, d)
        if identity is None:
            return 'other_task'
        trajectory = identity[1]
    if trajectory in protected.trajectories:
        return 'prior_trajectory'
    n = len(z)
    c, pos, f, stress = (np.asarray(r[k], dtype=np.float64) for k in ('cell', 'positions', 'forces', 'stress'))
    require(c.shape == (3, 3) and pos.shape == f.shape == (n, 3) and stress.shape == (6,), 'bad raw arrays')
    if r['pbc'] != [True]*3 or not all(np.isfinite(v).all() for v in (c, pos, f, stress, r['energy'])):
        return 'nonfinite_or_pbc'
    peak = float(np.linalg.norm(f, axis=1).max())
    if not -30 <= r['energy']/n <= 5 or peak > 50 or abs(stress).max() > 2:
        return 'label_bounds'
    if not 3*n <= abs(np.linalg.det(c)) <= 120*n or np.linalg.norm(np.linalg.inv(c), axis=0).max() > 1:
        return 'cell'
    keys, distance, _, _, _, wrapped = geometry.geometry(z, c, pos)
    if distance < .75:
        return 'short_contact'
    mic = keys[0].hex()
    if mic in train.mic or mic in protected.mic:
        return 'duplicate_geometry'
    contact = scan.contacts(z, c, wrapped, f)
    if contact is None:
        return 'contact_geometry'
    return (status, uid, parent, form, stem, tag[1], trajectory, n, peak, contact[2], contact[3], keys)


def inspect(task):
    path, source, pin, expected = task
    rows, counts = [], Counter()
    keys = train.keys.get(path.name, ())
    with lock.database(pinned(path, pin)) as env, env.begin() as txn:
        for key, raw in txn.cursor():
            if not key.isdigit():
                continue
            if int(key) in keys:
                counts['train_key'] += 1
                continue
            blob = zlib.decompress(raw)
            uid = lock.field(blob, 'sid')
            parent = uid.partition('_')[0]
            if parent in protected.parents:
                counts['protected_parent'] += 1
            elif uid in train.uids:
                counts['train_uid'] += 1
            else:
                result = candidate(blob, uid, parent, source)
                if isinstance(result, str):
                    counts[result] += 1
                else:
                    rows.append(result)
    total = sum(counts.values()) + len(rows)
    require(expected is None or total == expected, 'static row count mismatch')
    return total, counts, rows


class Coverage:
    def __init__(self):
        self.parents, self.forms, self.stems, self.trajectories = set(), set(), set(), set()
        self.pairs = Counter()
        self.counts = Counter()

    def add(self, row):
        _, _, parent, form, stem, _, trajectory, n, peak, endpoints, pairs, _ = row
        self.parents.add(parent)
        self.forms.add(form)
        self.stems.add(stem)
        self.trajectories.add(trajectory)
        self.pairs.update(pairs)
        self.counts.update(frames=1, atoms=n, high_frames=int(peak >= 5), peak_ge35=int(peak >= 35),
                           rare_frames=int(endpoints > 0), rare_endpoints=endpoints)

    def summary(self):
        return dict({k: self.counts[k] for k in ('frames', 'atoms', 'high_frames', 'peak_ge35',
                                                'rare_frames', 'rare_endpoints')},
                    parents=len(self.parents), formulas=len(self.forms), stems=len(self.stems),
                    trajectories=len(self.trajectories), rare_pair_types=len(self.pairs))


def census_sources(tasks, workers):
    rejected, raw = defaultdict(Counter), Counter()
    seen, seen_ids, best = set(), set(), {}
    groups = defaultdict(Coverage)
    with get_context('fork').Pool(workers) as pool:
        for i, (task, batch) in enumerate(zip(tasks, pool.imap(inspect, tasks), strict=True), 1):
            source = task[1]
            total, counts, rows = batch
            raw[source] += total
            rejected[source].update(counts)
            for row in rows:
                status, uid, parent, *_, hashes = row
                if uid in seen_ids or not seen.isdisjoint(hashes):
                    rejected[source]['duplicate_candidate'] += 1
                    continue
                seen.update(hashes)
                seen_ids.add(uid)
                band = '2-64' if row[7] <= 64 else '65-120'
                groups[status, source, band].add(row)
                rank = acquire.rank(uid)
                if parent not in best or rank < best[parent][0]:
                    best[parent] = (rank, row)
            if i % 100 == 0:
                print(f'{i}/{len(tasks)} members, {len(best)} distinct parents', flush=True)
    for source, total in raw.items():
        require(sum(rejected[source].values()) + sum(g.counts['frames'] for (_, s, _), g in groups.items()
                if s == source) == total, 'incomplete rejection accounting')
    require(sum(raw[k] for k in STATIC) == 11319164 and sum(raw[k] for k in thermal.HOT) == 614959
            and sum(raw[k] for k in thermal.EXPANDED) == 7000174, 'missing raw TRAIN members')
    # One deterministic ticket per parent globally. Enforce unique chemistry,
    # AFLOW stem and prototype tag again within the independent subset.
    frames = {'independent': Coverage(), 'augmentation': Coverage()}
    parents = {key: Coverage() for key in frames}
    by_relation = defaultdict(Coverage)
    unique = Coverage()
    tags = set()
    for parent in sorted(best, key=acquire.rank):
        _, row = best[parent]
        status = row[0].partition('/')[0]
        parents[status].add(row)
        by_relation[row[0]].add(row)
        if status == 'independent' and row[3] not in unique.forms and row[4] not in unique.stems and row[5] not in tags:
            unique.add(row)
            tags.add(row[5])
    for (status, _, _), g in groups.items():
        aggregate = frames[status.partition('/')[0]]
        for key in vars(g):
            getattr(aggregate, key).update(getattr(g, key))
    return dict(raw=raw, first_exclusion=rejected, eligible={k: g.summary() for k, g in frames.items()},
                by_relation_source_sites={'/'.join(k): g.summary() for k, g in groups.items()},
                one_per_parent_by_relation={k: g.summary() for k, g in by_relation.items()},
                one_per_parent={k: dict(g.summary(), rare_types_on_multiple_parents=sum(v >= 2 for v in g.pairs.values()))
                                for k, g in parents.items()}, independent_unique=unique.summary())


def collect(old, work, tasks, workers):
    # The parent removes the NFS scratch directory only after all processes
    # mapping contacts.so have exited (as in thermal_pool.collect).
    diverse.init_contacts(old, work)
    with (work/'counts.json').open('x') as out:
        json.dump(census_sources(tasks, workers), out, allow_nan=False)


def main():
    global boundary, census, history, scan, geometry, train, protected, vocabulary, limit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--max-sites', type=int, choices=(64, 120), default=120)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    a = parser.parse_args()
    root, dest, limit = a.cache.resolve(strict=True), a.receipt.resolve(), a.max_sites
    if not __debug__ or dest.exists() or dest.is_relative_to(ROOT) or not dest.is_relative_to(root):
        parser.error('enable assertions and choose a fresh receipt under the cache home, outside this checkout')
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'),
                      CUDA_VISIBLE_DEVICES='', TMPDIR=str(dest.parent))
    old = root/'loup-f-million/data'
    os.chdir(old)
    pinned(old/'members.json', thermal.growth.MEMBERS)
    sys.path.insert(0, str(million.RECIPE))
    import boundary
    import census
    import holdout_history as history
    import geometry
    import targeted_scan as scan
    acquire.history, lock.census = history, census
    diverse.scan, diverse.np = scan, np
    meta = json.loads(pinned(root/LOCK, PLAN['exclusion_only'][LOCK]).read_text())
    tasks = list(members(root, meta))
    protected = acquire.Boundary()
    protected.index(root)
    train, vocabulary = index_train(root, protected)
    protect_history(root, protected, train)
    prior_screens(root, protected, meta)
    report = dict(scope='Cached pre-screened TRAIN only. Counts are not a release or evidence of untouched labels.',
                  novelty='Disjoint from both split histories, acquisition arms, prior indexed pools and probes; '
                          'all raw archives had prior TRAIN prefiltering. No untouched-source claim.',
                  augmentation='Only active static TRAIN overlap allowed. Distinct UID, key and periodic geometry; '
                               'no cross-size formula reuse. Non-TRAIN and unknown-shape vetoes unchanged.',
                  selection='Seeded minimum UID hash per AGM across sources, then independent formulas/stems/tags.',
                  seed=acquire.SEED,
                  workers=a.workers, max_sites=limit, members=len(tasks), script_sha256=census.sha(Path(__file__)),
                  protected={k: len(v) for k, v in vars(protected).items()},
                  inputs_sha256={str(path.relative_to(root)): pin for path, _, pin, _ in tasks})
    print('Inventory complete:', report['protected'], flush=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        child = get_context('fork').Process(target=collect, args=(old, Path(tmp), tasks, a.workers))
        child.start()
        child.join()
        require(child.exitcode == 0, f'census worker exited with code {child.exitcode}')
        report.update(json.loads((Path(tmp)/'counts.json').read_text()))
    with dest.open('x') as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(report['eligible'], report['independent_unique'], flush=True)


if __name__ == '__main__':
    main()
