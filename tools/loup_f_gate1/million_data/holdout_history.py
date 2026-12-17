"""Identity-only exclusion index for lock_diverse.py. No upstream held-out files.

Use the SHA-pinned historical XYZ inventory that preceded long120, the million
panels, and the complete TRAIN ledgers. MP IDs and MD ensemble names do not
encode AFLOW stems. Missing annotations must widen, never shrink, exclusions.
"""

import csv
import json
import math
import re
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context

import boundary
import prepare_diverse as diverse
import prepare_million as baseline

DIVERSE = 'db4147616331d8d1754fdf06a184e5fc0424b51afa30195ddb78e41792a52036'
INVENTORY = '2148a6f9b2c8634bd83a11dab551f6cc10bb04cee8d978ca1054b49fb0ca26fb'
PROTOTYPES = {
    'long120': 'c94b4b3e2e2ec2743c645b1c465876d053ad9ea79a03bca3a5a477378c0e3a21',
    'balance': '041715187ff6a2c3afbaaa33af4311405021dca4eef15f1182b6faaee36d5454',
    'mp': 'be855b637602eafe6bebc0565dc4be56ce09f86c3987fa133e54278346af57a5',
}


def shape(formula):
    """Anonymous reduced stoichiometry, e.g. Ca2Fe1O6W1 -> (1,1,2,6)."""
    return tuple(sorted(map(int, re.findall('[0-9]+', formula))))


@lru_cache(None)
def stem_shape(stem):
    pattern = stem.split('_', 1)[0]
    if not re.fullmatch('(?:[A-Z][0-9]*)+', pattern):
        return None
    n = [int(x or 1) for x in re.findall('[A-Z]([0-9]*)', pattern)]
    divisor = math.gcd(*n)
    return tuple(sorted(v//divisor for v in n))


def xyz_index(item):
    # Local historical splits only. No XYZ energy, force or stress parsing.
    path, digest = item
    baseline.require_hash(path, digest)
    rows = set()
    for _, header, atoms in boundary.frames(path):
        if b' sid=' in header:
            _, parent = boundary.identity(header)
        elif b' mp_id=' in header:
            parent = header.split(b' mp_id=')[1].split()[0].decode()
        else:
            parent = ''
        species = Counter(a.split(None, 1)[0].decode() for a in atoms)
        divisor = math.gcd(*species.values())
        formula = ''.join(f'{s}{species[s]//divisor}' for s in sorted(species))
        rows.add((parent, formula))
    return rows


class History:
    def __init__(self):
        self.parents = set()
        self.formulas = set()
        self.stems = set()
        self.train_stems = set()
        self.annotated = set()
        self.unknown_mp = set()
        self.unknown_other = set()
        self.vocab = set()

    def block(self, parent, form):
        self.formulas.add(form)
        if parent:
            self.parents.add(parent)
        if parent not in self.annotated:
            unknown = self.unknown_mp if parent.startswith('mp-') else self.unknown_other
            unknown.add(shape(form))

    def ledger(self, path, digest, omat):
        baseline.require_hash(path, digest)
        with path.open() as fp:
            for row in csv.DictReader(fp):
                parent, form = row['parent'], row['reduced_formula']
                if omat:
                    assert row['uid'].startswith(parent+'_')
                    stem = row['family'].split(':')[0]
                    if stem:
                        self.train_stems.add(stem)
                        self.annotated.add(parent)
                self.block(parent, form)

    def freeze(self, root, million, targeted, radial, additions):
        manifest = additions/'diverse_audit.json'
        baseline.require_hash(manifest, DIVERSE)
        arms = json.loads(manifest.read_text())
        scale = json.loads(baseline.load('radial_data_audit.json', diverse.RADIAL_SHA256))
        prior = json.loads(baseline.load(scale['prefix_manifest'], scale['prefix_sha256']))
        source = json.loads(baseline.load('million_sources.json', baseline.SOURCE_SHA256))
        for head in boundary.heads:
            for folder, tag in ((million, 'prefix'), (targeted, 'extra')):
                self.ledger(folder/f'{head}.csv', prior[head][f'{tag}_csv_sha256'], head == 'omat24')
        self.ledger(radial/'omat24.csv', scale['omat24']['extra_csv_sha256'], True)
        assert len(self.parents) == arms['prefix_parents'] and len(self.formulas) == arms['prefix_formulas']
        for name in ('random', 'stratified'):
            self.ledger(additions/name/'omat24.csv', arms[name]['sha256']['omat24.csv'], True)
        self.stems.update(self.train_stems)
        for group, digest in PROTOTYPES.items():
            path = root/f'loup-f-{group}/panel/prototypes.csv'
            baseline.require_hash(path, digest)
            with path.open() as fp:
                for r in csv.DictReader(fp):
                    stem = r['prototype_stem']
                    if stem:
                        assert r['head'] == 'omat24' and stem == r['prototype'].split(':')[0]
                        self.stems.add(stem)
                        self.annotated.add(r['uid'].split('_', 1)[0])

        # All 23,885 protected frames plus pre-million challenges, prototypes,
        # pilots and discarded panels. Never follow raw parquet or LMDB paths
        # in this inventory (in particular, no upstream validation/test).
        path = root/'loup-f-long120/panel/pool.json'
        baseline.require_hash(path, INVENTORY)
        text = path.read_text()
        inputs, _ = json.JSONDecoder().raw_decode(text, re.search(r'"inputs":\s*', text).end())
        files = {v['sha256']: root/k for k, v in inputs.items() if k.endswith('.xyz')}
        assert len(files) == 164
        files.update({digest: root/k for k, digest in source['inputs'].items()})
        with get_context('fork').Pool(8) as pool:
            for rows in pool.imap_unordered(xyz_index, ((p, h) for h, p in files.items())):
                for parent, formula in rows:
                    self.block(parent, formula)
        self.annotated.clear()
        # The model vocabulary is the original joint prefix, not every element
        # occurring in the wider collection of historical experiments.
        self.vocab = {z for path in boundary.prefix for *_, zs in boundary.rows(path) for z in zs}
        assert len(self.vocab) == 83
        return dict(diverse_audit_sha256=DIVERSE, radial_audit_sha256=diverse.RADIAL_SHA256,
                    million_sources_sha256=baseline.SOURCE_SHA256, long120_pool_sha256=INVENTORY,
                    eval_prototype_sha256=PROTOTYPES, historical_xyz_digests=len(files),
                    parents=len(self.parents), reduced_formulas=len(self.formulas), stems=len(self.stems),
                    train_stems=len(self.train_stems), unannotated_mp_shapes=len(self.unknown_mp),
                    unannotated_other_shapes=len(self.unknown_other))
