#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Matched OMat24 TRAIN acquisitions from retained dynamics, never upstream test.

Barroso-Luque et al., arXiv:2410.12771 (CC BY 4.0). `index` is a metadata
screen of previously inspected TRAIN pools, not a certificate. Only `release`
rebuilds the complete history and may produce XYZ. Nothing is downloaded.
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
from pathlib import Path
from tempfile import TemporaryDirectory

from freeze import PLAN, ROOT, million, require
import lock_diverse as lock
import prepare_diverse as diverse
import thermal_pool as thermal
from thermal_hot import EXPANDED_POOL
from thermal_teacher import digest, serialize

# Prefix hashes pin the already filtered rows, archive member manifests and
# previous-pool vetoes. `new_formula` refers to the original census, not F3R.
POOLS = {
    'thermal60b': ('thermal55', thermal.INITIAL_POOL, '5b8cffb36aead63d744103dc297ff39366e2b62dfd0b9ce5479f9057b169af52'),
    'hot66': ('thermal66', thermal.HOT_POOL, 'ea73930040758d2a4e7745f339fe50f8c36694334b54be0baafe5f2ce9e662ee'),
    'growth103': ('prefix103', EXPANDED_POOL, '945bbb0b76be06586f658c6cdbe971e790d5da3084e0db1a8331654c3ac9940d'),
}
# Include every queried parent and *all* arms, not only the winners. The three
# arms in each packet share parents, but we verify their separate ledgers.
PAST = {
    'loup-f-refine/candidates61b/pool.csv': '061f8c59fc68635fa34228b4cec5c8874becdaa656a62fd5f48186972cd37e9e',
    'loup-f-refine/hot67/random.csv': 'a3ebb3cbea6bb3eae7c7969fb6a9a8113f147052297daa07fddf66dda73bcacb',
    'loup-f-refine/hot67/stratified.csv': '50c0604a87c50aed0a15d1c1d5ef299a9fd6caa932f24cfb60faf2029ee04488',
    'loup-f-refine/hot67/contact.csv': '598e66b16c95c273b68467863f56f1814b1468c4f9705105d8eba66d30082da6',
    'loup-f-refine/coverage104/random.csv': 'ac9d5617611455f1776d8eccf377b7d48bc5d278cbbf3c9a803eb5f9cf4ae659',
    'loup-f-refine/coverage104/stratified.csv': 'fb3695debc95d45c44b03e5163e1fd71e4ae9249e2973f08e59ad27c6f4881b2',
    'loup-f-refine/coverage104/cover.csv': '6a10914edf7ad7008af6b6203bc5a2b6d607f10c6c8ec91c6b797aab09a1388d',
    'loup-f-refine/fresh53/pool.csv': thermal.FRESH,
    'loup-f2-data/pressure-hull/confirm43/slots.csv': thermal.SLOTS,
    'loup-f2-data/pressure-hull/veto.csv': thermal.pressure.VETO,
    'loup-f2-data/harmonic-dev/cart/index.csv': thermal.growth.PANEL,
    'loup-f-long120/panel/reserved.csv': thermal.growth.PINS['loup-f-long120/panel/reserved.csv'],
    **{p: sha for p, sha in PLAN['exclusion_only'].items() if p.endswith('.csv')},
}
SEED = 'F3R-TRAIN-v1:'
TAG = re.compile(r'agm\d+_([A-Z0-9]+_\d+_spg\d+)_')


def rank(value):
    return hashlib.sha256((SEED + value).encode()).digest()


class Boundary:
    def __init__(self):
        self.parents = set()
        self.trajectories = set()
        self.forms = set()
        self.stems = set()
        self.shapes = set()
        self.tags = set()
        self.mic = set()

    def block(self, parent, form, family, uid='', trajectory='', mic='', tag=''):
        require(parent and form, 'cannot certify missing parent or formula')
        self.parents.add(parent)
        self.forms.add(form)
        if trajectory:
            self.trajectories.add(trajectory)
        if mic:
            self.mic.add(mic)
        match = TAG.match(uid)
        if match or tag:
            self.tags.add(tag or match[1])
        stem = family.partition(':')[0]
        if stem and history.stem_shape(stem) == history.shape(form):
            self.stems.add(stem)
        else:
            # MP IDs, MD ensemble labels and WBM tags are NOT AFLOW stems.
            self.shapes.add(history.shape(form))

    def ingest(self, r):
        self.block(r['parent'], r.get('reduced_formula') or r['formula'],
                   r.get('prototype_stem') or r.get('family', ''), r.get('uid', ''),
                   r.get('trajectory', ''), r.get('raw_mic_sha256', ''), r.get('tag') or r.get('prototype', ''))

    def index(self, root):
        controls = {}
        for name, pin in PAST.items():
            path = root / name
            if path.stem == 'stratified':
                continue  # consumed alongside random below
            million.require_hash(path, pin)
            with path.open() as f:
                if path.stem != 'random':
                    for r in csv.DictReader(f):
                        self.ingest(r)
                    continue
                other = path.with_name('stratified.csv')
                million.require_hash(other, PAST[str(other.relative_to(root))])
                with other.open() as g:
                    controls[path.parent.name] = self.control(csv.DictReader(f), csv.DictReader(g))
        return controls

    def control(self, random, stratified):
        # Reconstruct the historical controls, not fresh acquisitions. They
        # deliberately use four steps of one trajectory per independent parent.
        seen = [set(), set()]
        parents, sources = Counter(), Counter()
        atoms = 0
        for a, b in zip(random, stratified, strict=True):
            require(all(a[k] == b[k] for k in ('member', 'parent', 'trajectory', 'sites', 'reduced_formula')),
                    'unmatched random and stratified slots')
            parents[a['parent']] += 1
            sources[a['member'].split('/')[0]] += 1
            atoms += int(a['sites'])
            for ids, r in zip(seen, (a, b)):
                require(r['raw_mic_sha256'] not in ids, 'duplicate within acquisition arm')
                ids.add(r['raw_mic_sha256'])
                self.ingest(r)
        require(set(parents.values()) == {4}, 'bad historical parent exposure')
        return dict(frames=len(seen[0]), atoms=atoms, parents=len(parents), sources=sources,
                    shared_frames=len(seen[0].intersection(seen[1])))

    def unknown_matpes(self, root):
        # A cheap, monotone veto before touching the complete historical XYZ
        # inventory. Cover dropped parents too: the purge did not erase history.
        manifest = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))
        for key in ('matpes_million', 'matpes_targeted'):
            ledger = manifest['inputs'][key]['csv']
            path = root / ledger['path']
            million.require_hash(path, ledger['sha256'])
            with path.open() as f:
                reader = csv.reader(f)
                require(next(reader)[5] == 'reduced_formula', 'unexpected MatPES ledger')
                for fields in reader:
                    self.shapes.add(history.shape(fields[5]))

    def complete(self, root):
        data = root / 'loup-f2-data'
        old = history.History()
        audit = old.freeze(root, Path.cwd(), root/'loup-f-tensor/data/extra', root/'loup-f-radial-data/extra',
                           data/'diverse65')
        self.parents.update(old.parents)
        self.forms.update(old.formulas)
        self.stems.update(old.stems)
        self.shapes.update(old.unknown_mp, old.unknown_other)
        del old
        # Both superseded and accepted expansions, including alternate arms.
        for folder, pin in [('growth-release', '51b23afd0a31798ba50376eab401807d8d94616c74e157dac62e024af61dcfd4'),
                            ('protected-growth', PLAN['docs_sha256']['growth.json'])]:
            path = data / folder / 'growth.json'
            million.require_hash(path, pin)
            manifest = json.loads(path.read_text())
            for arm in ('random', 'novel'):
                ledger = path.parent / arm / 'omat24.csv'
                million.require_hash(ledger, manifest[arm]['sha256']['omat24.csv'])
                with ledger.open() as f:
                    for r in csv.DictReader(f):
                        self.block(r['parent'], r['reduced_formula'], r['family'], r['uid'])
        # Previous raw TRAIN screens also count, including rejected parents.
        # Use the lock's field allow-list. Do not follow quarantined_members.
        meta = data/'independent/locked/lock.json'
        million.require_hash(meta, PLAN['exclusion_only']['loup-f2-data/independent/locked/lock.json'])
        prior = json.loads(meta.read_text())
        for folder, files in [('probe', prior['probe_members']), ('official', prior['screened_strict_only']['members'])]:
            for name, pin in files.items():
                path = data / folder / name
                million.require_hash(path, pin)
                with lock.database(path) as env, env.begin() as txn:
                    for key, raw in txn.cursor():
                        if not key.isdigit():
                            continue
                        b = zlib.decompress(raw)
                        uid = lock.field(b, 'sid')
                        label = lock.META['parent_prototype_label'].search(b)
                        form = history.boundary.formula(bytes(sorted(lock.array(b, 'numbers'))))
                        self.block(uid.partition('_')[0], form, label[1].decode() if label else '', uid)
        return audit

    def reject(self, r):
        if r['parent'] in self.parents:
            return 'prior_parent'
        if r['trajectory'] in self.trajectories:
            return 'prior_trajectory'
        if r['raw_mic_sha256'] in self.mic:
            return 'periodic_duplicate'
        form = r['reduced_formula']
        # A species-preserving near duplicate, including supercells or any
        # perturbation, must have the same reduced formula. Exclude the whole
        # equivalence class, not only matches to a rounded-distance hash.
        if r['new_formula'] != '1' or form in self.forms:
            return 'prior_formula'
        stem = r['family']
        tag = TAG.match(r['uid'])
        shape = history.shape(form)
        if not stem or history.stem_shape(stem) != shape or not tag:
            return 'unknown_prototype'
        if stem in self.stems or tag[1] in self.tags:
            return 'prior_prototype'
        if shape in self.shapes:
            return 'unannotated_shape'
        return None


def candidates(root, veto, audit):
    survivors = []
    for pool, (_, pin, digest_audit) in POOLS.items():
        folder = root / 'loup-f2-data' / pool
        million.require_hash(folder / 'audit.json', digest_audit)
        manifest = json.loads((folder / 'audit.json').read_text())
        require(manifest['pool_sha256'] == pin, 'pool provenance mismatch')
        million.require_hash(folder / 'pool.csv', pin)
        counts = Counter()
        with (folder / 'pool.csv').open() as f:
            reader = csv.reader(f)
            require(next(reader) == thermal.COLUMNS, 'pool schema mismatch')
            for fields in reader:
                if fields[3] in veto.parents:
                    counts['prior_parent'] += 1
                    continue
                r = dict(zip(thermal.COLUMNS, fields, strict=True))
                reason = veto.reject(r)
                if reason:
                    counts[reason] += 1
                    continue
                source = r['member'].split('/')[0]
                require(source in manifest['archives'] and source in diverse.SOURCES
                        and r['trajectory'].startswith(r['parent'] + '_') and f'_{source}_' in r['trajectory']
                        and r['uid'] == r['trajectory'] + '_' + r['step'] and r['step'].isdecimal(), 'identity drift')
                counts['preliminary_frames'] += 1
                survivors.append(dict(pool=pool, **r))
        require(sum(counts.values()) == manifest['totals']['eligible'], 'incomplete index')
        audit[pool] = dict(pool_sha256=pin, counts=counts)
    audit['preliminary_parents'] = len({r['parent'] for r in survivors})
    audit['preliminary_stems'] = len({r['family'] for r in survivors})
    return survivors


def independent_rows(rows, audit):
    best = {}
    for r in rows:
        key = rank(r['uid'])
        if r['parent'] not in best or key < best[r['parent']][0]:
            best[r['parent']] = key, r
    # Collapse before drawing, so neither long trajectories nor repeated
    # chemistry receive extra tickets. Tie-breaking never uses labels.
    forms, seen, families = set(), set(), set()
    independent = []
    for parent in sorted(best, key=rank):
        r = best[parent][1]
        if r['reduced_formula'] in forms or r['raw_mic_sha256'] in seen or r['family'] in families:
            continue
        forms.add(r['reduced_formula'])
        seen.add(r['raw_mic_sha256'])
        families.add(r['family'])
        independent.append(r)
    audit.update(surviving_parents=len(best), independent=len(independent),
                 by_source=Counter(r['member'].split('/')[0] for r in independent))
    return independent


def matched(rows, count, audit):
    by_parent = {r['parent']: r for r in rows}
    samples = [diverse.Sample(r['member'].split('/')[0], int(r['key']), r['parent'], r['reduced_formula'],
                              r['family'], int(r['sites']), float(r['peak_eVA']), int(r['high_rare_sites']),
                              tuple(map(int, r['pairs'].split()))) for r in rows]
    random, stratified, _ = diverse.draw(samples, count, audit)
    require(all(a.block == b.block for a, b in zip(random, stratified, strict=True)), 'unmatched source/size')
    return {arm: [by_parent[r.parent] for r in selection] for arm, selection in
            [('random', random), ('stratified', stratified)]}


def materialize(root, arms):
    frames = {}
    groups = defaultdict(list)
    for r in {r['uid']: r for selection in arms.values() for r in selection}.values():
        groups[r['pool']].append(r)
    for pool, selected in groups.items():
        data = root / 'loup-f2-data'
        manifests = json.loads((data / pool / 'audit.json').read_text())['archives']
        # Verifies each selected LMDB member and row, SID, site count and
        # periodic MIC fingerprint before serializing native uncorrected E/F/S.
        chunks = serialize(root, data / POOLS[pool][0], selected, manifests)
        for r, chunk in zip(selected, chunks, strict=True):
            frames[r['uid']] = chunk
    return frames


def build(root, out, release, count):
    veto = Boundary()
    audit = dict(status='strict TRAIN' if release else 'screened metadata only; not TRAIN authorization',
                 seed=SEED, draw_seed=diverse.SEED, requested=count, historical_controls=veto.index(root))
    preliminary = candidates(root, veto, audit)
    if preliminary:
        veto.unknown_matpes(root)
    remaining = [r for r in preliminary if not veto.reject(r)]
    audit['excluded_by_missing_matpes_annotation'] = len(preliminary) - len(remaining)
    if remaining:
        audit['history'] = veto.complete(root)
        remaining = [r for r in remaining if not veto.reject(r)]
    audit['exclusions'] = {k: len(v) for k, v in vars(veto).items()}
    rows = independent_rows(remaining, audit)
    arms = {}
    if release:
        require(len(rows) >= count, f'{len(rows)} independent candidates for {count} requested; no relaxation')
        arms = matched(rows, count, audit)
    frames = materialize(root, arms) if release else {}
    out.mkdir()
    quarantine = out / 'excluded.csv'
    with quarantine.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['pool', *thermal.COLUMNS, 'reason'], lineterminator='\n')
        writer.writeheader()
        for r in preliminary:
            reason = veto.reject(r)
            if reason:
                writer.writerow(dict(r, reason=reason))
    audit['excluded_sha256'] = digest(quarantine)
    for name, selection in [('index', rows), *arms.items()]:
        path = out / f'{name}.csv'
        with path.open('x', newline='') as f:
            fields = ['pool', *thermal.COLUMNS] + (['frame_sha256'] if release and name != 'index' else [])
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selection)
        summary = dict(csv_sha256=digest(path), frames=len(selection), atoms=sum(int(r['sites']) for r in selection),
                       rare_endpoints=sum(int(r['high_rare_sites']) for r in selection),
                       sources=Counter(r['member'].split('/')[0] for r in selection))
        if release and name != 'index':
            xyz = path.with_suffix('.xyz')
            with xyz.open('xb') as f:
                f.writelines(frames[r['uid']] for r in selection)
            summary.update(xyz_sha256=digest(xyz))
        audit[name] = summary
    text = json.dumps(audit, indent=2, sort_keys=True)
    (out / 'audit.json').write_text(text + '\n')
    return text


def main():
    global history
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['index', 'release'])
    cli.add_argument('cache', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--count', type=int, help='required only for release')
    a = cli.parse_args()
    root, dest = a.cache.resolve(strict=True), a.output.resolve()
    if not __debug__ or dest.exists() or dest.is_relative_to(ROOT):
        cli.error('enable assertions and choose a fresh external output')
    if (a.action == 'release') != (a.count is not None) or (a.count is not None and a.count < 1):
        cli.error('only release takes --count, which must be positive')
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    os.chdir(root / 'loup-f-million/data')
    million.require_hash(Path('members.json'), thermal.growth.MEMBERS)
    sys.path.insert(0, str(million.RECIPE))
    import holdout_history as history
    import census
    lock.census = census
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / 'data'
        text = build(root, staging, a.action == 'release', a.count)
        staging.rename(dest)
    print(text)


if __name__ == '__main__':
    main()
