#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Offline overlap pilot, not a split or label importer. Alexandria, CC BY 4.0:
Cavignac et al., https://doi.org/10.1088/2515-7639/ae6620 (§§2.4,4.1).

Use the million-data CPU stack and archived integrity/v1, guard-v1 caches.
In a fresh private directory under CACHE retain these public metadata files:
BASE/subsample.py as subsample.txt (inspect only), BASE/pbe/{statistics,
benchmarks_pbe.csv} as statistics, ids.csv, and BASE/pbe/ listing as index.html.
Save each url(offset) response as page-<offset>.json. One GET per offset in
OFFSETS. No credentials, benchmark labels, archive reads or server-side code.
Compare the canonical ID digest after replay; OPTIMADE is a live catalog.

  C=/mnt/homes/zwingel
  export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTHONPATH=$C/loup-f-qualify/Prototype/site TMPDIR=$C XDG_CACHE_HOME=$C/.cache
  "$C/environments/mace_cueq_latest/bin/python" -B tools/loup_f3r_data/sources.alex.py "$C" "$C/loup-f3r-alex25-meta1" "$C/fresh.json"
"""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from freeze import PLAN, ROOT, million, require
from sources import acquire, ledger, pinned
from phonondb_pairs import boundary, shape

BASE = 'https://alexandria.icams.rub.de/data/geo_opt_paths/2025.07.02/'
API = 'https://alexandria.icams.rub.de/pbe/v1/structures'
FIELDS = ['immutable_id', 'chemical_formula_reduced', 'nsites', '_alexandria_space_group', 'last_modified']
TOTAL = 5777914
OFFSETS = [(2*i+1)*TOTAL//32 - 250 for i in range(16)]
PINS = {
    'index.html': 'eefe5f2eb18964f0bbee32ef686268c22ebf32808af1792296898afccea60999',
    'subsample.txt': 'ae22ba28d4590b8398822884ef350f702d64b280c26813933c1ad27cabf7272f',
    'statistics': '9658a9017b0e939d49160cf2b96f7b6cbad8d567d0b0d4901d8682e243069873',
    'ids.csv': 'f72bec462833e1ce8ef7540cffe335b694afc0a67d640a4dc72aa684a8a07966',
}
TRAIN = 'c9b65650e64e94e41b17c093a28dfc14f03add146ab199e5b75a3242c69b4430'
GUARD = '35f97a556a7de8b7eafafb4e1f3eaa30bbca42585cc6340bed6a4ab539cfd7dc'


def url(offset):
    return f"{API}?sort=id&page_limit=500&response_fields={'%2C'.join(FIELDS)}&page_offset={offset}"


def metadata(folder):
    files = {name: pinned(folder/name, pin) for name, pin in PINS.items()}
    listing = files['index.html'].read_text()
    archives = {}
    for key, pattern in [('json', r'pbe_(\d{4})\.json\.bz2'), ('aselmdb', r'pbe_traj_(\d{4})\.aselmdb')]:
        parts = re.findall(r'href="'+pattern+r'".*? (\d+)$', listing, re.M)
        require([int(i) for i, _ in parts] == list(range(454)), 'incomplete shard listing')
        sizes = [int(n) for _, n in parts]
        archives[key] = dict(files=len(parts), bytes=sum(sizes), first_bytes=sizes[0], last_bytes=sizes[-1])
    header, *ids = files['ids.csv'].read_text().splitlines()
    require(header == '# mat_id' and all(re.fullmatch('agm[0-9]+', i) for i in ids), 'not benchmark IDs')
    bench = set(ids)
    dates, sample = Counter(), {}
    total = sum(p.stat().st_size for p in files.values())
    for offset in OFFSETS:
        page = folder/f'page-{offset}.json'
        total += page.stat().st_size
        data = json.loads(page.read_bytes())
        meta = data['meta']
        require(meta['data_available'] == meta['data_returned'] == TOTAL and len(data['data']) == 500
                and meta['provider']['prefix'] == 'alexandria' and not data['included']
                and url(offset).endswith(meta['query']['representation']), 'different public projection')
        for r in data['data']:
            a = r['attributes']
            pid = r['id']
            require(re.fullmatch('agm[0-9]+', pid) and pid == a['immutable_id'] and a.keys() == set(FIELDS)
                    and pid not in sample and r['type'] == 'structures', 'ambiguous public identity')
            text = a['chemical_formula_reduced']
            parts = re.findall('([A-Z][a-z]?)([0-9]*)', text)
            counts = {s: int(v or 1) for s, v in parts}
            require(len(counts) == len(parts) and ''.join(s+v for s, v in parts) == text
                    and math.gcd(*counts.values()) == 1 and a['nsites'] % sum(counts.values()) == 0,
                    'malformed reduced formula')
            form = ''.join(f'{s}{counts[s]}' for s in sorted(counts))
            sample[pid] = form, a['nsites'], a['_alexandria_space_group']
            dates[a['last_modified']] += 1
    require(list(sample) == sorted(sample) and total <= 32*2**20, 'page order or budget')
    return sample, bench, dict(base=BASE, sha256=PINS, metadata_bytes=total, partitions=archives,
                               statistics=files['statistics'].read_text().splitlines(), benchmark_rows=len(ids),
                               benchmark_unique_ids=len(bench), catalog_records=TOTAL, modified=dates,
                               urls=[url(i) for i in OFFSETS], sample_rows=len(sample),
                               sample_id_formula_sites_spacegroup_sha256=hashlib.sha256(
                                   json.dumps(sample, separators=(',', ':')).encode()).hexdigest())


def train(cache, sample, bench, pressure):
    # Audit populations, not presentations. Keep only the identity columns.
    index = cache/'loup-f3r-integrity'
    guard = json.loads(pinned(index/'guard-v1/integrity.guard.json', GUARD).read_text())
    drops = {r['uid'] for r in guard['adjacent']}
    require(len(drops) == 6, 'changed guard')
    wanted = {v[0] for v in sample.values()}
    matched, guarded, benchmark_ids, all_forms = defaultdict(set), set(), set(), set()
    pressure_ids, by_block = set(), Counter()
    rows = dropped = 0
    with pinned(index/'v1/frames.csv', TRAIN).open(newline='') as stream:
        reader = csv.reader(stream)
        cols = next(reader)
        u, p, f, s, n = [cols.index(k) for k in ('uid','parent','reduced_formula','stem','sites')]
        for r in reader:
            rows += 1
            pid, form = r[p], r[f]
            if form in wanted:
                all_forms.add(form)
            if r[u] in drops:
                dropped += 1
                continue
            if form in wanted:
                guarded.add(form)
            if pid in bench:
                benchmark_ids.add(pid)
                by_block[r[0]] += 1
            if pid in pressure:
                pressure_ids.add(pid)
            if pid in sample:
                match = acquire.TAG.match(r[u])
                sites = float(r[n])
                require(sites.is_integer(), 'nonintegral TRAIN cell size')
                matched[pid].add((form, r[s], match[1] if match else '', int(sites)))
    require(rows == 2019167 and dropped == 6, 'wrong TRAIN ledger')
    return guarded, matched, dict(train_sha256=TRAIN, guard_sha256=GUARD, frames=rows, guarded_frames=rows-dropped,
                                  benchmark_parent_intersection=len(benchmark_ids), benchmark_rows_by_block=by_block,
                                  pressure_wbm_parent_intersection=len(pressure_ids),
                                  benchmark_and_pressure_wbm_parent_intersection=len(benchmark_ids & pressure_ids),
                                  sampled_formulas_in_original=len(all_forms), sampled_formulas_in_guarded=len(guarded))


def controls(root):
    # Direct overlap only. Historical TRAIN studies are not validation panels.
    # No raw upstream split, old LMDB, independent labels or archive access.
    vocab, parents, forms, shapes = boundary(root)
    groups, unannotated = {}, set(shapes)
    for path, digest in acquire.PAST.items():
        if not (path.startswith('loup-f2-data/') or path.startswith('loup-f-long120/')
                or path in PLAN['exclusion_only']):
            continue
        ids, chem = set(), set()
        for r in ledger(root/path, digest):
            ids.add(r['parent'])
            form = r.get('reduced_formula') or r['formula']
            chem.add(form)
            if not (r.get('prototype_stem') or r.get('family')):
                unannotated.add(shape(form))
        parents.update(ids)
        forms.update(chem)
        groups[path] = ids, chem
    purge = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))
    mp_shapes = set()
    for block in ('matpes_million', 'matpes_targeted'):
        pin = purge['inputs'][block]['csv']
        mp_shapes.update(shape(r['reduced_formula']) for r in ledger(root/pin['path'], pin['sha256']))
    return vocab, parents, forms, shapes, mp_shapes, unannotated, groups


def compare(root, sample, bench):
    vocab, parents, forms, shapes, mp_shapes, unannotated, groups = controls(root)
    train_forms, matched, index = train(root, sample, bench, groups['loup-f2-data/pressure-hull/veto.csv'][0])
    # Distinguish new chemistry, new polymorph and repeat parent. No role for
    # the static space group as a substitute for an AFLOW parent stem.
    overlap = Counter(dict.fromkeys(('train_agm_formula_conflict', 'train_agm_missing_stem_or_tag',
                                     'train_agm_cell_size_differs', 'train_agm_spacegroup_differs'), 0))
    classes, direct, outside, distinct = Counter(), Counter(), Counter(), defaultdict(set)
    possible = Counter()
    for pid, (form, sites, sg) in sample.items():
        if pid in matched:
            relation = 'same_agm'
            links = matched[pid]
            if any(row[0] != form for row in links):
                overlap['train_agm_formula_conflict'] += 1
            if any(not row[1] or not row[2] for row in links):
                overlap['train_agm_missing_stem_or_tag'] += 1
            if any(row[3] != sites for row in links):
                overlap['train_agm_cell_size_differs'] += 1
            if any(row[2] and not row[2].endswith(f'_spg{sg}') for row in links):
                overlap['train_agm_spacegroup_differs'] += 1
        elif form in train_forms:
            relation = 'new_agm_seen_formula'
        else:
            relation = 'new_agm_new_formula'
        classes[relation] += 1
        hits = dict(official_benchmark_agm=pid in bench, control_parent=pid in parents, control_formula=form in forms,
                    protected_bp100_shape=shape(form) in shapes, pre_purge_mp_shape=shape(form) in mp_shapes,
                    site_limit=not 2 <= sites <= 120, out_of_vocabulary=not vocab.issuperset(re.findall('[A-Z][a-z]?', form)))
        overlap.update(k for k, v in hits.items() if v)
        if not any(v for k, v in hits.items() if k != 'pre_purge_mp_shape'):
            direct[relation] += 1
            distinct[relation].add(form)
            if not hits['pre_purge_mp_shape']:
                outside[relation] += 1
                if shape(form) not in unannotated:
                    possible[relation] += 1
    require(classes.total() == len(sample), 'incomplete pilot')
    return dict(training=index, classes=classes, overlapping_flags=overlap,
                controls={path: dict(parent=len(sample.keys() & ids), formula_rows=sum(v[0] in chem for v in sample.values()),
                                     official_benchmark_ids=len(bench & ids)) for path, (ids, chem) in groups.items()},
                outside_direct_flags_before_mp_shape={k: direct[k] for k in classes},
                also_outside_pre_purge_mp_shape={k: outside[k] for k in classes},
                also_outside_missing_family_control_shapes={k: possible[k] for k in classes},
                distinct_formulas_before_mp_shape={k: len(v) for k,v in distinct.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache','metadata','receipt'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root, folder, dest = args.cache.resolve(strict=True), args.metadata.resolve(strict=True), args.receipt.resolve()
    require(__debug__ and folder.is_relative_to(root) and dest.is_relative_to(root) and not dest.exists()
            and not dest.is_relative_to(ROOT), 'use fresh receipt in cache home')
    sample, bench, meta = metadata(folder)
    report = compare(root, sample, bench)
    report.update(public=meta, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  attribution='Alexandria CC BY 4.0 https://alexandria.icams.rub.de/about.html ; '
                              'Cavignac et al. https://doi.org/10.1088/2515-7639/ae6620 . Reduced formulas normalized; aggregate overlaps only.',
                  linkage='Published subsample.py keys JSON by mat_id, constructs sid=mat_id_i_j with reversed runs '
                          'and steps, and applies optional test_ids exclusions only to the ASE output. It writes '
                          'atoms.info via db.write(atoms) without explicit data=. Actual SID persistence, step identity '
                          'and exclusion coverage in ASE are unverified. No AGM-to-partition manifest in the listing.',
                  labels='Converter uses last electronic e_fr_energy, eV/angstrom forces, stress=-0.1*GPa*Voigt(kbar). '
                         'PAW 5.2 PBE/+U merits a separate head, not OMat24 PAW 5.4 or MatPES pure PBE 64. '
                         'Audit SCF and stress independently: converter checks len(step) rather than electronic step '
                         'count and compares ASE stress with 8000/GPa, not an 80 GPa threshold.',
                  scope='16 systematic 500-record windows of the ID-sorted public 3D PBE catalog, not random trajectories. '
                        'The official benchmark list is a veto, not an attribution of every ID to WBM.',
                  benchmark_scope='ID intersections are not frame matches or assignments to benchmark tiers. '
                                  'The pressure/WBM veto includes multiple pressures and governs additions, not a '
                                  'retrospective claim of split independence for historical TRAIN.',
                  limitation='Direct flags are not admission. Missing parent stems/tags, all history, trajectory/step, '
                             'geometry and E/F/S still require separate checks. No split proof or yield extrapolation.')
    with dest.open('x') as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(report['classes'], report['overlapping_flags'], flush=True)


if __name__ == '__main__':
    main()
