#!/usr/bin/env python3
"""Index unconsumed OMat24 TRAIN dynamics; no evaluation labels or scoring.

Barroso-Luque et al., https://arxiv.org/abs/2410.12771 (CC BY 4.0).
Inputs: thermal_shards.py archive prefixes, pressure_train.py vetoes and the
original TRAIN provenance retained for prepare_growth.py. Linux CPU only.
This produces candidates, not a split: never count repeated trajectory steps
as new parents. No geometry, force or composition ranking before vetoes.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import lmdb
import numpy as np
import prepare_diverse as diverse
import prepare_growth as growth
import pressure_train as pressure
from prepare_million import RECIPE, require_hash

MANIFESTS = {
    'aimd-from-PBE-1000-npt': '3e6a3b30cd867fb21a9fc53ab737adecaee3d6f80ea3a8b98bdd0e3c92bec84f',
    'aimd-from-PBE-1000-nvt': '9b315530d6fa70ad0ed10fb30318907707cf14fcba2a320ce212e5fdb323aaec',
    'aimd-from-PBE-3000-npt': '46c7aa9c1cca553ebc9438f666fde56ce509cbef24704ad9afffa1eab27be639',
    'aimd-from-PBE-3000-nvt': '571aa6253d011e50986f4b27557df7ee04e1cc42bdc90d006c5ead1a05942270',
    'rattled-relax': 'd3f66bfd7bc459e713a73199ac0b4c65f59763e1d6ebc6baf6b885ec4cb9cede',
}
HOT = {
    'aimd-from-PBE-3000-npt': '0ff1efae1f7db388543a4704d8302ceeef083553437be585ba1285dabd6c4295',
    'aimd-from-PBE-3000-nvt': '4d91a0845b37a8a520ff09d129a0835e0d90cc2e0ead3cf9a9066cb273335ee6',
}
INITIAL_POOL = '6d15241308bf868038efa89d96284742d3d5553533fb07deb192be3c8184e650'
RESERVE_INDEX = '9f6c3f19e6ab170d9a8168f4eaee1692cd409d3ae4ed66695b9cd96756bea3c1'
FRESH = '770727090a729a94101083931a22c539f5d26bceca20740b9ce248ec90d592f6'
SLOTS = '2cebe585a12ccf47bb9331197992ba8c9c592c0cec9e6a2673e870984b77417c'
COLUMNS = ['member', 'key', 'uid', 'parent', 'trajectory', 'step', 'reduced_formula',
           'new_formula', 'family', 'sites', 'peak_eVA', 'min_A', 'high_rare_sites',
           'pairs', 'raw_mic_sha256', 'raw_row_sha256']


def freeze(root, fresh, workers):
    global vocab, parents, held, stems, previous, veto, tags, shapes
    vocab, parents, held, stems, previous, veto = growth.freeze(root, workers)
    pressure_dir = root/'loup-f2-data/pressure-hull'
    elements, excluded, forms, shapes, tags, prior = pressure.restrictions(root, pressure_dir/'veto.csv')
    assert vocab == {growth.boundary.Z[s] for s in elements}
    parents.update(excluded)
    held.update(forms)
    previous.update(prior)
    # Veto entire prospective committee pool and both replay variants,
    # not just the parents actually acquired by the winning sampler.
    for path, digest in [(fresh, FRESH), (pressure_dir/'confirm43/slots.csv', SLOTS)]:
        require_hash(path, digest)
        with path.open() as f:
            for row in csv.DictReader(f):
                parents.add(row['parent'])
                previous.add(row.get('reduced_formula') or row['formula'])
    for path, digest in pressure.EXTRA.items():
        if 'protected-growth/' not in path:
            continue
        with pressure.require_file(root/path, digest).open() as f:
            veto.update(bytes.fromhex(r['raw_mic_sha256']) for r in csv.DictReader(f))


def eligible(source, r):
    d = r['data']
    identity = diverse.identify(source, d)
    if identity is None:
        return 'other_task'
    parent, trajectory, step = identity
    if parent in parents:
        return 'prior_parent'
    z = bytes(r['numbers'])
    if not 2 <= len(z) <= max_sites or not vocab.issuperset(z):
        return 'size_or_vocabulary'
    form = growth.boundary.formula(bytes(sorted(z)))
    if form in held:
        return 'held_formula'
    shape = pressure.shape(form)
    stem = (d.get('parent_prototype_label') or '').split(':')[0]
    tag = d['parent_id'].partition('_')[2]
    if not tag or not stem or growth.history.stem_shape(stem) != shape:
        return 'unknown_prototype'
    if stem in stems or tag in tags or shape in shapes:
        return 'held_prototype'
    n = len(z)
    cell, pos, force, stress = (np.array(r[k], dtype=np.float64) for k in ('cell', 'positions', 'forces', 'stress'))
    assert force.shape == pos.shape == (n, 3) and cell.shape == (3, 3) and stress.shape == (6,)
    if r['pbc'] != [True]*3 or not all(np.isfinite(a).all() for a in (cell, pos, force, stress, r['energy'])):
        return 'nonfinite_or_pbc'
    peak = float(np.linalg.norm(force, axis=1).max())
    if not -30 <= r['energy']/n <= 5 or peak > 50 or abs(stress).max() > 2:
        return 'labels'
    if not 3*n <= abs(np.linalg.det(cell)) <= 120*n or np.linalg.norm(np.linalg.inv(cell), axis=0).max() > 1:
        return 'cell'
    keys, distance, _, _, _, wrapped = growth.prep.geometry(z, cell, pos)
    if distance < .75 or not veto.isdisjoint(keys):
        return 'min_distance_or_duplicate'
    contact = diverse.scan.contacts(z, cell, wrapped, force)
    if contact is None:
        return 'contact_geometry'
    _, _, sites, codes = contact
    return keys, (d['sid'], parent, trajectory, step, form, int(form not in previous), stem,
                  n, peak, distance, sites, ' '.join(map(str, codes)), keys[0].hex())


def scan(task):
    raw, member, pin = task
    path = raw/member
    require_hash(path, pin)
    counts = Counter()
    accepted = []
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as env, env.begin() as txn:
        for k, b in txn.cursor():
            if not k.isdigit():
                continue
            result = eligible(path.parent.name, growth.census.read(b))
            if isinstance(result, str):
                counts[result] += 1
                continue
            keys, row = result
            accepted.append((keys, (member, int(k), *row, hashlib.sha256(b).hexdigest())))
    return member, counts, accepted


def build(raw, out, workers, manifests):
    jobs = []
    for source, pin in manifests.items():
        manifest = raw/source/'members.json'
        require_hash(manifest, pin)
        for member, metadata in json.loads(manifest.read_text())['members'].items():
            jobs.append((raw, member, metadata['sha256']))
    counts, report, seen = Counter(), {}, set()
    ledger = out/'pool.csv'
    with ledger.open('x') as out_file, get_context('fork').Pool(workers) as pool:
        writer = csv.writer(out_file, lineterminator='\n')
        writer.writerow(COLUMNS)
        for member, rejected, rows in pool.imap(scan, jobs):
            source = member.split('/')[0]
            rejected['digit_keys'] = sum(rejected.values()) + len(rows)
            for keys, row in rows:
                if not seen.isdisjoint(keys):
                    rejected['duplicate_append'] += 1
                    continue
                seen.update(keys)
                writer.writerow(row)
                rejected['eligible'] += 1
            assert sum(rejected.values()) == 2*rejected['digit_keys']
            report.setdefault(source, Counter()).update(rejected)
            counts.update(rejected)
    print(counts, flush=True)
    if not counts['eligible']:
        raise ValueError('empty train-only pool')
    summary = {'archives': manifests, 'by_source': report, 'totals': counts, 'pool_sha256': growth.census.sha(ledger)}
    if manifests is HOT:
        summary.update(previous_pool=INITIAL_POOL, withheld_formulas=RESERVE_INDEX, max_sites=max_sites)
    (out/'audit.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')


def collect(old, work, root, fresh, raw, workers, hot):
    global max_sites
    max_sites = 120 if hot else 64
    # The contact library must be unmapped before cleaning its directory:
    # NFS may retain an open inode as .nfs* until the loading process exits.
    diverse.init_contacts(old, work)
    freeze(root, fresh, workers)
    if hot:
        # The longer compressed prefixes overlap the original LMDBs. Exclude
        # whole parents (including unqueried siblings), not just selected IDs.
        pool, reserve = hot
        require_hash(pool, INITIAL_POOL)
        require_hash(reserve, RESERVE_INDEX)
        with pool.open() as f:
            for r in csv.DictReader(f):
                parents.add(r['parent'])
                previous.add(r['reduced_formula'])
                veto.add(bytes.fromhex(r['raw_mic_sha256']))
        with reserve.open() as f:
            held.update(r['reduced_formula'] for r in csv.DictReader(f))
    print('Protected', len(parents), 'parents', len(held), 'formulas', len(stems), 'stems', len(tags), 'tags', flush=True)
    release = work/'release'
    release.mkdir()
    build(raw, release, workers, HOT if hot else MANIFESTS)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('cache_root', 'prefixes', 'committee_pool', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--workers', type=int, default=6)
    cli.add_argument('--hot', type=Path, nargs=2, metavar=('PRIOR_POOL_CSV', 'RESERVE_CSV'),
                     help='3000 K only, 1536 MiB prefixes, up to 120 sites; exclude prior parents and reserve formulas')
    args = cli.parse_args()
    root, raw, fresh, out = (p.resolve() for p in (args.cache_root, args.prefixes, args.committee_pool, args.output))
    hot = [p.resolve() for p in args.hot] if args.hot else None
    if not __debug__ or out.exists() or out.is_relative_to(RECIPE.parents[2]) or args.workers < 1:
        cli.error('enable assertions, use positive workers and choose a new output outside the repository')
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    old = root/'loup-f-million/data'
    os.chdir(old)
    require_hash(Path('members.json'), growth.MEMBERS)
    sys.path.insert(0, str(RECIPE))
    import boundary
    import census
    import holdout_history
    import prepare
    import targeted_scan
    growth.boundary, growth.census, growth.history, growth.prep = boundary, census, holdout_history, prepare
    diverse.scan, diverse.np = targeted_scan, np
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        child = get_context('fork').Process(target=collect, args=(old, work, root, fresh, raw, args.workers, hot))
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f'thermal census failed with exit code {child.exitcode}')
        (work/'release').rename(out)


if __name__ == '__main__':
    main()
