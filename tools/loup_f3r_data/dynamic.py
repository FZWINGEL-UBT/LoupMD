#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Private TRAIN-only OMat24 trajectory inventory, never an XYZ release.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771 (CC BY 4.0).
Pin the scale boundary before index, then the index receipt before qa.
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
from multiprocessing import get_context
from pathlib import Path

import lmdb

from freeze import PLAN, million
from scale_base import HOME, MEMBERS, MEMBER_PIN, digest, pinned, require, save
from acquire import TAG, lock, thermal, diverse
import scale_boundary

SIGNED = 'd3c67cf781ac0ab0f9f5febd219d1f4a711d4e26c1c1bcb597bbac537bce06b1'
SEED = b'loup-f3r-mixed-dynamics-v1:'
DATA = HOME/'loup-f2-data'
BOUNDARY = HOME/'loup-f3r-scale-boundary-v1/boundary.json'
IDENTITY = 'edition source shard key uid parent trajectory step reduced_formula family stem tag sites relation raw_row_sha256'.split()


def rank(uid):
    return hashlib.sha256(SEED + uid.encode()).digest()


def members(meta):
    """Use only the longest signed 241018 prefixes and five 251210 TRAIN DBs."""
    old = json.loads(pinned(Path(__file__).with_name('sources.json'), SIGNED).read_text())
    banned = meta['banned_members']
    denied = set(banned.values())
    allowed = meta['screened_members']
    locked = meta['locked_keys']
    require(sum(len(set(locked.get(k, []))) for k in allowed) == 183 and
            set(locked) <= set(allowed) | set(banned), 'unknown locked keys')
    jobs, skipped = {}, {}

    def add(edition, base, source, member, pin, size=None):
        path = base/member
        if member in banned or pin in denied:
            skipped[member] = 'banned_member'
            return
        if edition == 241018:
            signed = old['inputs_sha256'].get(str(path.relative_to(HOME)))
        else:
            signed = allowed.get(member)
        if signed != pin or not path.is_file() or path.resolve() != path or (size and path.stat().st_size != size):
            skipped[member] = 'uncertain_member'
            return
        require(member not in jobs, member)
        jobs[member] = dict(edition=edition, source=source, path=str(path.relative_to(HOME)), sha256=pin,
                            skip=sorted(map(int, locked.get(member, []))))

    for folder, pins in [('thermal66', thermal.HOT), ('prefix103', thermal.EXPANDED)]:
        base = DATA/folder
        for source, manifest in pins.items():
            info = json.loads(pinned(base/source/'members.json', manifest).read_text())
            require(info['url'] == lock.BASE + source + '.tar.gz', 'unexpected TRAIN origin')
            for name, row in info['members'].items():
                require(re.fullmatch(source+r'/db_\d+\.aselmdb', name), name)
                add(241018, base, source, name, row['sha256'], row['bytes'])
    for source, (_, pin) in diverse.SOURCES.items():
        add(251210, DATA/'official', source, diverse.member(source), pin)
    require(len(jobs) + len(skipped) == 266, 'unexpected TRAIN archive count')
    return jobs, skipped, old['raw']


def identity(blob, source):
    # Compressed JSON also contains labels. Extract only whitelisted identity
    # fields until the hard partition, lineage and trajectory checks pass.
    data = {}
    for key, regex in lock.META.items():
        match = regex.search(blob)
        if not match:
            return 'missing_' + key
        data[key] = match[1].decode()
    uid = data['sid']
    tag = TAG.match(uid)
    if not tag or data['calc_id'] != source or not uid.startswith(data['parent_id'] + '_'):
        return 'unknown_source_or_parent'
    rec = diverse.identify(source, data)
    if not rec:
        return 'other_task'
    parent, traj, step = rec
    z = bytes(lock.array(blob, 'numbers'))
    if not 2 <= len(z) <= 120 or not vocab.issuperset(z):
        return 'size_or_vocabulary'
    form = boundary.formula(bytes(sorted(z)))
    family = data['parent_prototype_label']
    stem = family.partition(':')[0]
    relation = partition.reason(uid, parent, form, len(z), stem, tag[1], traj)
    if relation.startswith('deny/'):
        return relation
    require(relation in ('repeat', 'novel'), relation)
    return uid, parent, traj, step, form, family, stem, tag[1], len(z), relation


def scan(member):
    job = jobs[member]
    path = HOME/job['path']
    counts, best, steps, ambiguous = Counter(), {}, defaultdict(set), set()
    skip = {str(k).encode() for k in job['skip']}
    with lmdb.open(str(pinned(path, job['sha256'])), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
        for key, raw in txn.cursor():
            if not key.isdigit():
                continue
            if key in skip:
                counts['locked_key'] += 1
                continue
            item = identity(zlib.decompress(raw), job['source'])
            if isinstance(item, str):
                counts[item] += 1
                continue
            uid, parent, traj, step, *tail = item
            counts[item[-1]] += 1
            steps[traj].add(uid.rsplit('_', 1)[1])
            order = (rank(uid), member, int(key))
            if parent in best:
                prior, row = best[parent]
                if tuple(tail) != row[8:-1]:
                    ambiguous.add(parent)
                if prior <= order:
                    continue
            best[parent] = order, (job['edition'], job['source'], member, int(key), *item, hashlib.sha256(raw).hexdigest())
    require(counts['locked_key'] == len(skip), 'locked keys not fully accounted')
    if job['edition'] == 251210:
        require(sum(counts.values()) == diverse.SOURCES[job['source']][0], 'changed official subsplit')
    return counts, best, steps, ambiguous


def write(path, fields, records):
    with path.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(records)
    return digest(path)


def index(out, workers, totals, report):
    counts, best, ambiguous = defaultdict(Counter), {}, set()
    overlap, parents = defaultdict(Counter), defaultdict(set)
    seen = defaultdict(set)
    # The UID prefix up to the last underscore is the trajectory. Include
    # the exact final token so that zero padding cannot conflate two SIDs.
    names = sorted(jobs, key=lambda m: (jobs[m]['edition'], jobs[m]['source'], m))
    with get_context('fork').Pool(workers) as pool:
        for i, (name, batch) in enumerate(zip(names, pool.imap(scan, names), strict=True), 1):
            rejects, candidates, steps, conflicts = batch
            job = jobs[name]
            label = str(job['edition']) + '/' + job['source']
            counts[label].update(rejects)
            parents[label].update(candidates)
            ambiguous.update(conflicts)
            for traj, tokens in steps.items():
                known = seen[traj]
                overlap[label]['additional_trajectories'] += int(not known)
                overlap[label]['additional_uids'] += len(tokens - known)
                known.update(tokens)
            for parent, (order, row) in candidates.items():
                if parent in best:
                    prior, old = best[parent]
                    if old[8:-1] != row[8:-1]:
                        ambiguous.add(parent)
                    if prior <= order:
                        continue
                best[parent] = order, row
            if i % 25 == 0 or i == len(names):
                print(i, 'members;', len(best), 'metadata parents before ambiguity check', flush=True)
    details = {}
    for label, c in counts.items():
        source = label.split('/')[1]
        if label.startswith('241018/') and not report['skipped']:
            require(sum(c.values()) == totals[source], label)
        eligible = c['repeat'] + c['novel']
        details[label] = dict(raw=sum(c.values()), first_reason=c, eligible=eligible,
                              distinct_parents=len(parents[label]), **overlap[label],
                              duplicate_uids=eligible - overlap[label]['additional_uids'])
    rows = [row for order, row in sorted(best.values()) if row[5] not in ambiguous]
    report.update(by_source=details, raw=sum(v['raw'] for v in details.values()),
                  eligible_rows=sum(v['eligible'] for v in details.values()),
                  eligible_uids=sum(map(len, seen.values())), trajectories=len(seen), parents=len(best),
                  ambiguous_parents=len(ambiguous), nominees=len(rows), relation=Counter(r[-2] for r in rows),
                  nominees_sha256=write(out/'nominees.csv', IDENTITY, rows))
    return report


def setup(boundary_sha):
    global partition, boundary, vocab, jobs
    require(__debug__ and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('OPENBLAS_NUM_THREADS') == '1',
            'CPU stack with assertions required')
    os.environ.update(LOUPF_DATA_ROOT=str(HOME), LOUPF_TRAIN_LMDB=str(HOME/'loup-f-balance/data/raw'))
    pinned(MEMBERS, MEMBER_PIN)
    os.chdir(MEMBERS.parent)
    sys.path.insert(0, str(million.RECIPE))
    import boundary
    partition = scale_boundary.prospective(HOME, boundary_sha)
    meta = json.loads(pinned(BOUNDARY, boundary_sha).read_text())
    jobs, skipped, totals = members(meta)
    purge = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))
    vocab = {boundary.Z[s] for s in purge['vocabulary']}
    return skipped, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('boundary_sha256')
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    out = args.out.resolve()
    os.umask(0o077)
    require(out.parent == HOME and not out.exists(), 'fresh private directory in NFS home required')
    skipped, totals = setup(args.boundary_sha256)
    out.mkdir()
    report = dict(boundary_sha256=args.boundary_sha256, script_sha256=digest(Path(__file__)),
                  scope='TRAIN identity screen only. Not a release.', seed=SEED.decode(), workers=args.workers,
                  skipped=skipped, sources_sha256=SIGNED, manifest_sha256=thermal.HOT | thermal.EXPANDED,
                  member_index_sha256=MEMBER_PIN, members=len(jobs))
    print('Approved members', len(jobs), 'skipped', skipped, flush=True)
    index(out, args.workers, totals, report)
    path = out/'inventory.json'
    save(path, report)
    print(digest(path), 'inventory.json', report['relation'], flush=True)


if __name__ == '__main__':
    main()
