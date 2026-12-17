#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Check signed private OMat24 nominees. No model, acquisition or XYZ output.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771. CC BY 4.0.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import lmdb
import numpy as np
import orjson

import dynamic as dyn
from freeze import PLAN, training_blocks
from scale_base import HOME, FRAMES, FRAME_PIN, digest, pinned, require, save
from scale_overlay import load_overlay

GEOMETRY = '5dd908042e016195d656f4bebf57022b0f059d2c3cd1ee6624c58b38991ac5ac'
QUALITY = ('peak_eVA min_A volume_A3_per_atom reciprocal_max weight energy_eV_per_atom max_abs_stress_eVA3 '
           'drift_eVA low_sites high_sites raw_mic_sha256 serialized_mic_sha256 frame_sha256 '
           'raw_xyz_sha256 raw_grid_sha256 serialized_xyz_sha256 serialized_grid_sha256 scf').split()


def serialized(src, offset, length, sha, uid, formula):
    """Fingerprint a released TRAIN frame, decoding only cell, species and positions."""
    src.seek(int(offset))
    block = src.read(int(length))
    require(hashlib.sha256(block).hexdigest() == sha, 'TRAIN bytes changed')
    n, header, *atoms = block.splitlines()
    require(dyn.boundary.identity(header)[0] == uid and int(n) == len(atoms), 'TRAIN identity')
    cell = np.fromstring(header.split(b'Lattice="')[1].split(b'"')[0], sep=' ').reshape(3, 3)
    fields = [line.split(None, 4) for line in atoms]
    z = bytes(dyn.boundary.Z[a[0].decode()] for a in fields)
    require(dyn.boundary.formula(bytes(sorted(z))) == formula, 'TRAIN formula')
    pos = np.asarray([a[1:4] for a in fields], dtype=float)
    return geometry.geometry(z, cell, pos)[0]


def history(rows):
    """Read the signed TRAIN ledger once, not the protected sources.

    All fingerprints encode species and size. Only a matching composition
    and site count can collide; seek those signed XYZ frames for a check of
    the serialized coordinates as well. Include the six dropped rows as vetoes.
    """
    global excluded, controls
    excluded = set(map(bytes.fromhex, dyn.partition.hard['mic']))
    controls = defaultdict(list)
    cells = {(r['reduced_formula'], r['sites']) for r in rows}
    uids = {r['uid'] for r in rows}
    traj = {r['trajectory'] for r in rows}
    keys = {(r['shard'], r['key']) for r in rows}
    require(len(uids) == len(traj) == len(keys) == len(rows) == len({r['parent'] for r in rows}), 'nominee duplicates')
    paths = {k: HOME/r['xyz']['path'] for k, r in zip(PLAN['training_order'], training_blocks(), strict=True)}
    checked = 0
    with pinned(FRAMES, FRAME_PIN).open(newline='') as f, ExitStack() as stack:
        files = {}
        reader = csv.reader(f)
        cols = next(reader)
        require(cols[7:10] == ['uid', 'parent', 'reduced_formula'] and cols[14:21] ==
                ['trajectory','step','raw_mic_sha256','frame_sha256','byte_offset','bytes','sites'], 'G schema')
        for total, r in enumerate(islice(reader, 2019167), 1):
            require(r[7] not in uids and r[14] not in traj and (r[5], r[6]) not in keys, 'G identity collision')
            if (r[9], int(float(r[20]))) not in cells:
                continue
            excluded.add(bytes.fromhex(r[16]))
            if r[0] not in files:
                files[r[0]] = stack.enter_context(paths[r[0]].open('rb'))
            excluded.update(serialized(files[r[0]], r[18], r[19], r[17], r[7], r[9]))
            if r[2] == 'omat24' and r[0] != 'random':
                controls[r[8]].append(float(r[21]))
            checked += 1
    require(total == 2019167, 'G census size')
    return checked


def periodic(data, z):
    n = len(z)
    cell = np.asarray(dyn.lock.array(data, 'cell'), dtype=float).reshape(3, 3)
    pos = np.asarray(dyn.lock.array(data, 'positions'), dtype=float).reshape(n, 3)
    if dyn.lock.array(data, 'pbc') != [True]*3 or not (np.isfinite(cell).all() and np.isfinite(pos).all()):
        return 'nonfinite_or_pbc'
    if not 3*n <= abs(np.linalg.det(cell)) <= 120*n or np.linalg.norm(np.linalg.inv(cell), axis=0).max() > 1:
        return 'cell'
    keys, distance, _, vpa, recip, wrapped = geometry.geometry(z, cell, pos)
    if distance < .75:
        return 'short_contact'
    # OMat24 uses round-trip float strings for wrapped coordinates. Compute
    # both MIC and both cell-based keys before parsing any E/F/S values.
    printed, distance2, *_ = geometry.geometry(z, cell, wrapped)
    if distance2 < .75:
        return 'rounding_contact'
    if not excluded.isdisjoint(keys + printed):
        return 'duplicate_G_or_protected'
    return cell, wrapped, distance, vpa, recip, keys, printed


def electronic_status(r):
    # A finite label or a finished trajectory is not evidence that the SCF
    # cycle converged. Do not interpret ionic convergence of an optimization.
    flags = [data[k] for data in (r, r['data'], r.get('key_value_pairs', {}))
             for k in ('scf_converged', 'converged_electronic', 'electronic_converged', 'is_scf_converged')
             if k in data]
    if any(v is False or v == 0 for v in flags):
        return 'failed'
    return 'confirmed' if flags and all(v is True for v in flags) else 'unknown'


def verify(row, data):
    uid, source = row['uid'], row['source']
    require(hashlib.sha256(data).hexdigest() == row['raw_row_sha256'], 'raw row drift')
    blob = zlib.decompress(data)
    identity = dyn.identity(blob, source)
    require(not isinstance(identity, str) and list(identity) == [row[k] for k in dyn.IDENTITY[4:-1]], 'identity drift')
    z = bytes(dyn.lock.array(blob, 'numbers'))
    check = periodic(blob, z)
    if isinstance(check, str):
        return check
    cell, wrapped, distance, vpa, reciprocal, keys, printed = check
    r = orjson.loads(blob)
    d = r['data']
    scf = electronic_status(r)
    if scf == 'failed':
        return 'failed_scf'
    require(dyn.diverse.identify(source, d) == (row['parent'], row['trajectory'], row['step']) and
            d['sid'] == uid and d['parent_prototype_label'] == row['family'], 'raw metadata drift')
    n = len(z)
    if row['edition'] == 251210:
        require(bytes(dyn.diverse.array(r, 'numbers', [n], 'int64')) == z, 'species drift')
        c, pos = dyn.diverse.unpack(r, n)
        require(dyn.diverse.array(r, 'pbc', [3], 'bool') == [True]*3, 'PBC drift')
    else:
        require(bytes(r['numbers']) == z, 'species drift')
        c, pos = (np.asarray(r[k], dtype=float) for k in ('cell', 'positions'))
        require(r['pbc'] == [True]*3, 'PBC drift')
    f, stress = (np.asarray(r[k], dtype=float) for k in ('forces','stress'))
    require(np.array_equal(c, cell) and pos.shape == f.shape == (n, 3) and stress.shape == (6,), 'invalid arrays')
    delta = (pos - wrapped) @ np.linalg.inv(cell)
    require(np.max(np.abs((delta - np.rint(delta)) @ cell)) <= 1e-10, 'raw position drift')
    e = float(r['energy'])/n
    if not (np.isfinite(f).all() and np.isfinite(stress).all() and np.isfinite(e)):
        return 'nonfinite_label'
    norm = np.linalg.norm(f, axis=1)
    peak = float(norm.max())
    s = float(np.abs(stress).max())
    drift = float(np.linalg.norm(f.mean(axis=0)))
    if not -30 <= e <= 5 or s > 2 or peak > 50:
        return 'label_bounds'
    if drift > .001:
        return 'force_drift'
    # Only an in-memory round trip: no structures or labels are released.
    text = prep.serialize(False, r, z, cell, wrapped, uid, peak)
    size, head, *atoms = text.splitlines()
    zz, cc, pos, ff, energy, ss = geometry.decode((size, head, atoms))
    require(dyn.boundary.identity(head) == (uid, row['parent']) and z == zz and np.array_equal(cc, cell)
            and np.array_equal(pos, wrapped) and np.array_equal(ff, f) and energy == r['energy']
            and np.array_equal(ss, stress[[0,5,4,5,1,3,4,3,2]]), 'serialization drift')
    weight = float(head.rsplit(b' weight=', 1)[1])
    require(weight == float(f'{min(1.0, (35/peak)**1.5) if peak else 1.0:.9g}'), 'weight drift')
    return (peak, distance, float(vpa), float(reciprocal), weight, e, s, drift, int(sum(norm < .5)),
            int(sum(norm >= 5)), keys[0].hex(), printed[0].hex(), hashlib.sha256(text).hexdigest(),
            keys[1].hex(), keys[2].hex(), printed[1].hex(), printed[2].hex(), scf), keys + printed


def check_member(task):
    member, rows = task
    job = dyn.jobs[member]
    path = HOME/job['path']
    results = []
    with lmdb.open(str(pinned(path, job['sha256'])), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
        for r in rows:
            require(r['key'] not in job['skip'] and job['edition'] == r['edition'] and job['source'] == r['source'], member)
            results.append((r, verify(r, txn.get(str(r['key']).encode()))))
    return results


class Summary:
    def __init__(self):
        self.stats = Counter()
        self.forms, self.stems, self.elements = set(), set(), set()
        self.chemistry = Counter()
        self.drift = 0.

    def add(self, r):
        self.forms.add(r['reduced_formula'])
        self.stems.add(r['stem'])
        symbols = re.findall(r'[A-Z][a-z]?', r['reduced_formula'])
        self.elements.update(symbols)
        self.chemistry.update(symbols)
        self.drift = max(self.drift, r['drift_eVA'])
        densities = controls.get(r['parent'], [])
        repeat = r['relation'] == 'repeat'
        require(bool(densities) == repeat, 'inconsistent G parent status')
        self.stats.update(tickets=1, atoms=r['sites'], repeat=int(repeat), novel=int(not repeat),
                          above64=int(r['sites'] > 64), low_sites=r['low_sites'], high_sites=r['high_sites'],
                          peak_gt35=int(r['peak_eVA'] > 35), stress_gt1=int(r['max_abs_stress_eVA3'] > 1),
                          drift_gt_0p0001=int(r['drift_eVA'] > .0001),
                          unknown_scf=int(r['scf'] == 'unknown'),
                          parent_volume_within_5pct=int(any(abs(r['volume_A3_per_atom']/v - 1) <= .05 for v in densities)))

    def summary(self):
        return dict(self.stats, formulas=len(self.forms), stems=len(self.stems), elements=len(self.elements),
                    max_drift_eVA=self.drift, element_frame_counts=self.chemistry)


def audit(out, workers, rows):
    batches = defaultdict(list)
    for r in rows:
        batches[r['shard']].append(r)
    counts = defaultdict(Counter)
    eligible = []
    with get_context('fork').Pool(workers) as pool:
        for batch in pool.imap(check_member, batches.items()):
            for row, result in batch:
                source = str(row['edition']) + '/' + row['source']
                if isinstance(result, str):
                    counts[source][result] += 1
                else:
                    values, keys = result
                    row.update(zip(QUALITY, values, strict=True))
                    eligible.append((row, keys))
    seen, final = set(), []
    totals, groups = Summary(), defaultdict(Summary)
    for r, keys in sorted(eligible, key=lambda x: dyn.rank(x[0]['uid'])):
        source = str(r['edition']) + '/' + r['source']
        if not seen.isdisjoint(keys):
            counts[source]['duplicate_candidate'] += 1
            continue
        seen.update(keys)
        counts[source]['tickets'] += 1
        totals.add(r)
        for key in (source, r['source'], r['relation']):
            groups[key].add(r)
        final.append(r)
    require(sum(sum(c.values()) for c in counts.values()) == len(rows), 'incomplete accounting')
    require(len({r['frame_sha256'] for r in final}) == len(final), 'duplicate frame bytes')
    fields = dyn.IDENTITY + QUALITY
    pin = dyn.write(out/'tickets.csv', ['frame', *fields], ([i, *(r[k] for k in fields)] for i,r in enumerate(final)))
    novel = [r for r in final if r['relation'] == 'novel']
    novel_pin = dyn.write(out/'novel.csv', fields, ([r[k] for k in fields] for r in novel))
    return dict(first_reason=counts, total=totals.summary(), breakdown={k:v.summary() for k,v in groups.items()},
                tickets_sha256=pin, ticket_count=len(final), novel_sha256=novel_pin, novel_count=len(novel))


def main():
    global geometry, prep
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('inventory_sha256')
    parser.add_argument('overlay_sha256')
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4, choices=range(1,7))
    args = parser.parse_args()
    os.umask(0o077)
    src, out = args.index.resolve(strict=True), args.out.resolve()
    require(src.parent == out.parent == HOME and not out.exists(), 'need fresh private output under NFS home')
    inv = json.loads(pinned(src/'inventory.json', args.inventory_sha256).read_text())
    require(digest(Path(dyn.__file__)) == inv['script_sha256'], 'changed index logic')
    skipped, _ = dyn.setup(inv['boundary_sha256'])
    require(inv['skipped'] == skipped and inv['members'] == len(dyn.jobs), 'changed source approvals')
    pinned(Path('tmp/geometry.so'), GEOMETRY)
    import geometry
    import prepare as prep
    # The legacy unpacker normally gets NumPy from its holdout initializer.
    # Supply only that dependency; never initialize its historical holdouts.
    dyn.diverse.np = np
    with pinned(src/'nominees.csv', inv['nominees_sha256']).open(newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == dyn.IDENTITY, 'wrong schema')
        rows = list(reader)
    require(len(rows) == inv['nominees'], 'incomplete nominees')
    denied = load_overlay(args.overlay_sha256)
    overlay_rejects = Counter(r['relation'] for r in rows if r['reduced_formula'] in denied)
    rows = [r for r in rows if r['reduced_formula'] not in denied]
    print('Supplemental exclusions before TRAIN EFS', overlay_rejects, flush=True)
    for r in rows:
        for key in ('edition','key','step','sites'):
            r[key] = int(r[key])
    checked = history(rows)
    print(checked, 'G serialized composition matches checked', flush=True)
    out.mkdir()
    report = audit(out, args.workers, rows)
    report.update(raw=inv['raw'], members=inv['members'], skipped=inv['skipped'], by_source=inv['by_source'],
                  metadata=dict((k, inv[k]) for k in ('eligible_rows', 'eligible_uids', 'trajectories',
                                                     'parents', 'ambiguous_parents', 'nominees', 'relation')),
                  nominees_sha256=inv['nominees_sha256'], metadata_script_sha256=inv['script_sha256'])
    report.update(scope='OMat24 TRAIN only, private exclusion tickets, NOT a release',
                  index_sha256=args.inventory_sha256, boundary_sha256=inv['boundary_sha256'],
                  overlay_sha256=args.overlay_sha256, overlay_rejects=overlay_rejects, post_overlay_nominees=len(rows),
                  script_sha256=digest(Path(__file__)), frames_sha256=FRAME_PIN, geometry_sha256=GEOMETRY,
                  workers=args.workers, G_serialized_frames=checked)
    target = out/'qa.json'
    save(target, report)
    print(digest(target), 'qa.json', report['ticket_count'], 'tickets', flush=True)


if __name__ == '__main__':
    main()
