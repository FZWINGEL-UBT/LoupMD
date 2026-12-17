#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Identity-only, CPU census of the MatPES PBE TRAIN remainder. No release.

Kaplan et al., https://arxiv.org/abs/2503.04070 (BSD-3-Clause). Reproduce
from the checkout with the million-data Python stack (no upstream requests):

  C=/mnt/homes/zwingel
  export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTHONPATH=$C/loup-f-qualify/Prototype/site TMPDIR=$C XDG_CACHE_HOME=$C/.cache
  "$C/environments/mace_cueq_latest/bin/python" -B tools/loup_f3r_data/sources.matpes.py "$C" "$C/fresh.json"

Anonymous counts can veto but never supply a missing parent prototype.
The pinned release lacks parent annotations. Stop before labels, geometries,
raw OMat probes or any release path. A changed schema requires a new audit.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from freeze import PLAN, ROOT, million, require
import acquire
import joint_split
from sources import GROWTH_OLD, ledger, pinned

COLUMNS = ['matpes_id', 'functional', 'mp_id', 'nsites', 'species',
           'provenance.original_mp_id', 'provenance.md_step']


def selected(root, purge):
    # Match raw zero-based positions AND UIDs. Keep every pre-purge identity.
    rows = {}
    for block in ('matpes_million', 'matpes_targeted'):
        pin = purge['inputs'][block]['csv']
        for r in ledger(root/pin['path'], pin['sha256']):
            key = int(r['key'])
            require(r['shard'] == 'train.parquet' and key not in rows, 'invalid TRAIN key')
            rows[key] = (r['uid'], r['parent'], r['reduced_formula'], int(r['sites']))
    require(len(rows) == 327731, 'wrong pre-purge count')
    return rows


def historical(root, manifest, history, boundary):
    # Earlier TRAIN selections, pilots and held panels: identity and species
    # only. Do not follow raw data paths from this inventory.
    seen = joint_split.exclusions(root)
    path = root/'loup-f-long120/panel/pool.json'
    text = pinned(path, history.INVENTORY).read_text()
    inputs, _ = json.JSONDecoder().raw_decode(text, re.search(r'"inputs":\s*', text).end())
    files = {v['sha256']: k for k, v in inputs.items() if k.endswith('.xyz')}
    files.update({pin: k for k, pin in manifest['inputs'].items()})
    require(len(files) == 166, 'wrong historical identity inventory')
    for pin, name in files.items():
        for _, h, atoms in boundary.frames(pinned(root/name, pin)):
            uid = re.search(rb'\bmatpes_id=([^\s]+)', h)
            parent = re.search(rb'\bmp_id=([^\s]+)', h)
            form = boundary.formula(bytes(sorted(boundary.Z[a.split(None, 1)[0].decode()] for a in atoms)))
            seen.add(uid[1].decode() if uid else '', parent[1].decode() if parent else '', form)
    seen.parents.update(('mp-1093742', 'mp-23339', 'mp-27852', 'mp-976181'))
    seen.formulas.update(('Cu1Fe1Hf2', 'Br1Na1O3', 'Cl2Hg3Te2', 'B1H4Na1'))
    return seen


def prior_forms(root, purge):
    # All static/trajectory TRAIN blocks, both growth variants, prior pools,
    # pressure/WBM, harmonic, reserve and independent exclusion metadata.
    # For an unannotated candidate even an annotated prior shape can veto.
    pins = dict(acquire.PAST)
    for name, block in purge['inputs'].items():
        if not name.startswith('matpes_'):
            pin = block['csv']
            pins[pin['path']] = pin['sha256']
    for folder, pin in [(PLAN['growth'], PLAN['docs_sha256']['growth.json']),
                        ('loup-f2-data/growth-release', GROWTH_OLD)]:
        growth = json.loads(pinned(root/folder/'growth.json', pin).read_text())
        for arm in ('random', 'novel'):
            pins[f'{folder}/{arm}/omat24.csv'] = growth[arm]['sha256']['omat24.csv']
    for name, (_, pin, _) in acquire.POOLS.items():
        pins[f'loup-f2-data/{name}/pool.csv'] = pin
    forms, mp = set(), set()
    for name, pin in pins.items():
        for r in ledger(root/name, pin):
            forms.add(r.get('reduced_formula') or r['formula'])
            if r['parent'].startswith('mp-'):
                mp.add(r['parent'])
    return forms, mp


class Group:
    def __init__(self):
        self.counts = Counter()
        self.parents = set()
        self.forms = set()
        self.shapes = set()

    def add(self, parent, form, shape, step, n):
        self.counts['frames'] += 1
        self.counts['sites'] += n
        self.counts['static' if step is None else 'md_snapshots'] += 1
        self.parents.add(parent)
        self.forms.add(form)
        self.shapes.add(shape)

    def summary(self):
        return dict(self.counts, parents=len(self.parents), formulas=len(self.forms), shapes=len(self.shapes))


def census(root, history, boundary, manifest, source):
    purge = json.loads(million.load('holdout_purge.json', PLAN['docs_sha256']['holdout_purge.json']))
    chosen = selected(root, purge)
    selected_parents = {r[1] for r in chosen.values()}
    selected_forms = {r[2] for r in chosen.values()}
    selected_shapes = set(map(history.shape, selected_forms))
    seen = historical(root, manifest, history, boundary)
    other, mp = prior_forms(root, purge)
    seen.formulas.update(other)
    seen.parents.update(mp)
    all_shapes = set(map(history.shape, seen.formulas))
    vocab = set(purge['vocabulary'])
    groups, exclusions = defaultdict(Group), defaultdict(Counter)
    raw_ids = set()
    matched = 0
    for batch in source.iter_batches(batch_size=8192, columns=COLUMNS, use_threads=False):
        cols = batch.columns
        fields = (*cols[:-1], *cols[-1].flatten())
        for uid, functional, parent, n, species, alias, step in zip(*(c.to_pylist() for c in fields), strict=True):
            key = len(raw_ids)
            require(uid and uid not in raw_ids and parent and parent == alias and functional == 'PBE'
                    and len(species) == n, 'ambiguous TRAIN identity')
            raw_ids.add(uid)
            form = boundary.formula(bytes(sorted(boundary.Z[s] for s in species)))
            if key in chosen:
                require(chosen[key] == (uid, parent, form, n), 'ledger mismatch')
                matched += 1
                continue
            size = '1' if n < 2 else '2-64' if n <= 64 else '65-120' if n <= 120 else '121+'
            shape = history.shape(form)
            row = (parent, form, shape, step, n)
            groups['outside_pre_purge/'+size].add(*row)
            if uid in seen.uids:
                reason = 'other_historical_uid'
            elif not 2 <= n <= 120:
                reason = 'site_limit'
            elif not vocab.issuperset(species):
                reason = 'vocabulary'
            elif parent in selected_parents:
                reason = 'pre_purge_parent_or_trajectory'
            elif parent in seen.parents:
                reason = 'other_prior_parent_or_trajectory'
            elif form in selected_forms or form in seen.formulas:
                reason = 'prior_formula'
            elif shape in selected_shapes:
                reason = 'pre_purge_unannotated_shape'
            elif shape in all_shapes:
                reason = 'other_prior_shape'
            else:
                # sources.candidate / acquire.Boundary.reject require a signed
                # parent stem. Neither an MP ID nor an MD step supplies one.
                groups['missing_parent_annotation/'+size].add(*row)
                reason = 'missing_parent_annotation'
            exclusions[size][reason] += 1
    remainder = len(raw_ids) - matched
    rejected = sum(c.total() for c in exclusions.values())
    require(matched == len(chosen) and len(raw_ids) == 382202 and rejected == remainder,
            'incomplete accounting: full history, geometry and label review required')
    return dict(raw_train=len(raw_ids), matched_pre_purge=matched, outside_pre_purge=remainder,
                outside_earlier_uids=remainder-sum(c['other_historical_uid'] for c in exclusions.values()),
                prior_mp_parents=len(selected_parents), prior_mp_formulas=len(selected_forms),
                prior_mp_shapes=len(selected_shapes), first_exclusion=exclusions,
                populations={k: v.summary() for k, v in groups.items()}, certified_independent=remainder-rejected,
                low_cn_and_low_force_coverage=None, training_steps_added=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    root, dest = args.cache.resolve(strict=True), args.receipt.resolve()
    if not __debug__ or dest.exists() or dest.is_relative_to(ROOT) or not dest.is_relative_to(root):
        parser.error('enable assertions; choose a fresh receipt under the cache home, outside this checkout')
    os.environ.update(CUDA_VISIBLE_DEVICES='', LOUPF_DATA_ROOT=str(root),
                      LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'))
    os.chdir(root/'loup-f-million/data')
    pinned(Path('members.json'), acquire.thermal.growth.MEMBERS)
    sys.path.insert(0, str(million.RECIPE))
    import boundary
    import holdout_history as history
    import census as recipe
    manifest = json.loads(million.load('million_sources.json', million.SOURCE_SHA256))
    pin = manifest['matpes']
    source = pq.ParquetFile(pinned(recipe.mat, pin['sha256']))
    schema = source.schema_arrow
    meta = json.loads(schema.metadata[b'matpes'])
    require(pin['split'] == 'train' and meta['source'] == 'MatPES-PBE-2025.3-train.jsonl'
            and meta['functional'] == 'PBE' and len(schema) == 28 and schema.field('provenance').type.num_fields == 7
            and not any('prototype' in k.lower() for k in schema.names), 'review changed source or annotations')
    report = census(root, history, boundary, manifest, source)
    report.update(script_sha256=recipe.sha(Path(__file__)), source=pin, columns=COLUMNS,
                  scope='TRAIN-only metadata. Outside pre-purge is not never-seen: prior screens included all raw rows.',
                  policy='UID, size/vocabulary, parent closure across ensembles/steps, reduced formula, anonymous '
                         'stoichiometry, mandatory source parent prototype. Earlier failures short-circuit later vetoes.',
                  limitation='No parent AFLOW stem in this release. No raw OMat probes, geometry, CN, E/F/S selection, '
                             'release, or training. Null coverage means not measured, not physically absent.',
                  comparability='MatPES: pure PBE, PAW PBE 64, controlled smearing (https://arxiv.org/abs/2503.04070). '
                                'OMat24 uses PAW 5.4 and selective +U (https://arxiv.org/abs/2410.12771). '
                                'Alexandria uses PAW 5.2 and selective +U (https://doi.org/10.1088/2515-7639/ae6620); '
                                'MPtrj mixes MP GGA/+U and also supplies corrected energies (https://doi.org/10.6084/m9.figshare.23713842.v2). '
                                'Unit conversion does not align total energies, forces or stresses across PAW, U or spin branches. No merging.')
    with dest.open('x') as out:
        json.dump(report, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
    print(report['first_exclusion'], flush=True)


if __name__ == '__main__':
    main()
