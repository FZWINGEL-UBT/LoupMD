#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Offline identity-only check of ONE sampled Alexandria shard and TRAIN AGMs.

Use the CPU environment and metadata directory from sources.alex.py. The only
additional input there is pbe_traj_0453.aselmdb, not the paired full paths.
Do not fetch other shards or open benchmark labels. Example:

  C=/mnt/homes/zwingel
  export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export PYTHONPATH=$C/loup-f-qualify/Prototype/site TMPDIR=$C XDG_CACHE_HOME=$C/.cache
  "$C/environments/mace_cueq_latest/bin/python" -B tools/loup_f3r_data/sources.lineage.py "$C" "$C/loup-f3r-alex25-meta1" "$C/fresh.json"

Cavignac et al. https://doi.org/10.1088/2515-7639/ae6620; De Breuck et al.
https://arxiv.org/abs/2610.14891. Alexandria, CC BY 4.0, aggregate counts.
"""

import argparse
import csv
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import lmdb

from freeze import ROOT, require
from sources import ledger, pinned

BASE = 'https://alexandria.icams.rub.de/data/geo_opt_paths/2025.07.02/'
SHARD = 'pbe_traj_0453.aselmdb'
PINS = {
    SHARD: 'b67c7de71d68aacfaaf531ca73957b4eeb444338eac08cbfb0a70f9fbb2544f8',
    'ids.csv': 'f72bec462833e1ce8ef7540cffe335b694afc0a67d640a4dc72aa684a8a07966',
    'loup-f2-data/pressure-hull/flags.csv': '979419d94a91bbdd693595fd824b8890717bc3d636b8438a4704e4d6afcdf1e0',
    'loup-f2-data/pressure-hull/veto.csv': '0cc144da28394b0f30e9f3c65c3f5967e07a24182f71fc58c5169bef924596a4',
    'loup-f3r-integrity/v1/frames.csv': 'c9b65650e64e94e41b17c093a28dfc14f03add146ab199e5b75a3242c69b4430',
}


def lineage(path):
    # As in lock_diverse.py, compressed JSON interleaves metadata with DFT
    # arrays. Inspect field names and identity patterns only, never json.loads.
    fields = re.compile(rb'"([A-Za-z0-9_]+)"\s*:')
    empty = re.compile(rb'"data"\s*:\s*\{\s*\}')
    sid = re.compile(rb'"sid"\s*:\s*"agm[0-9]+_[0-9]+_[0-9]+"')
    names = Counter()
    count = no_data = matches = agm = 0
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as db, db.begin() as txn:
        for key, raw in txn.cursor():
            if key == b'nextid':
                continue
            require(key.isdigit(), 'unrecognized auxiliary LMDB key')
            blob = zlib.decompress(raw)
            count += 1
            names.update({k.decode('ascii') for k in fields.findall(blob)})
            no_data += bool(empty.search(blob))
            matches += bool(sid.search(blob))
            agm += b'agm' in blob.lower()
    require(count == no_data == 1180 and not (matches or agm or names['sid']), 'revisit lineage conclusion')
    return dict(url=BASE+'pbe/'+SHARD, bytes=path.stat().st_size, rows=count, empty_data=no_data,
                sid_matches=matches, agm_token_rows=agm, rows_by_field=names,
                producer=BASE+'subsample.py',
                conclusion='No usable AGM/run/step link in this sampled shard. The producer sets atoms.info.sid '
                           'but calls db.write(atoms) without data=. Generic unique_id cannot establish lineage. '
                           'No other shard tested. Require a verified producer crosswalk or re-export.')


def overlap(root, ids):
    # pressure_train.veto retains the union of 182427 ambient + six pressure
    # indices but discards the pressure values. Do not assign a pressure level.
    path = 'loup-f2-data/pressure-hull/flags.csv'
    ambient = {r['mat_id']: (r['unique_prototype'], r['unique_prototype_agm']) for r in ledger(root/path, PINS[path])}
    path = 'loup-f2-data/pressure-hull/veto.csv'
    union = {r['parent'] for r in ledger(root/path, PINS[path])}
    header, *rows = ids.read_text().splitlines()
    official = set(rows)
    require(header == '# mat_id' and len(official) == 214722 and len(ambient) == 182427
            and len(union) == 190101 and ambient.keys() <= union <= official, 'changed cohort containment')
    groups = {'ambient_wbm_matpes': set(ambient), 'pressure_union_not_ambient': union - ambient.keys(),
              'other_official_benchmark_unclassified': official - union}
    by_id = {pid: group for group, cohort in groups.items() for pid in cohort}
    counts = defaultdict(Counter)
    parents = defaultdict(set)
    path = 'loup-f3r-integrity/v1/frames.csv'
    with pinned(root/path, PINS[path]).open(newline='') as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        p, block, head = [columns.index(k) for k in ('parent', 'block', 'head')]
        for row in reader:
            pid = row[p]
            group = by_id.get(pid)
            if group is not None:
                require(row[head] == 'omat24', 'not an AGM row')
                parents[group].add(pid)
                counts[group][row[block]] += 1
    require(sum(len(x) for x in parents.values()) == 2839 and sum(x.total() for x in counts.values()) == 3070,
            'different TRAIN or benchmark inventory')
    flags = Counter('/'.join(ambient[pid]) for pid in parents['ambient_wbm_matpes'])
    return dict(cohorts={group: dict(catalog_ids=len(ids), train_parents=len(parents[group]),
                                    train_rows=counts[group].total(), train_rows_by_block=counts[group])
                         for group, ids in groups.items()},
                ambient_parent_flags_unique_prototype_then_unique_prototype_agm=flags,
                benchmark_ids=BASE+'pbe/benchmarks_pbe.csv',
                flags='https://alexandria.icams.rub.de/data/matpes/wbm/testset_flags.csv',
                scope='Distinct parent links, not geometry, label or test-frame matches. Ambient takes precedence '
                      'over pressure in the union. The remaining benchmark IDs carry no cohort in this ID list. '
                      'The six guarded TRAIN drops are MatPES only and cannot change AGM counts.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'metadata', 'receipt'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    root, folder, dest = args.cache.resolve(strict=True), args.metadata.resolve(strict=True), args.receipt.resolve()
    require(folder.is_relative_to(root) and dest.is_relative_to(root) and not dest.is_relative_to(ROOT)
            and not dest.exists(), 'choose fresh receipt in cache home')
    report = dict(shard=lineage(pinned(folder/SHARD, PINS[SHARD])),
                  overlap=overlap(root, pinned(folder/'ids.csv', PINS['ids.csv'])), inputs_sha256=PINS,
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  attribution='Alexandria, https://creativecommons.org/licenses/by/4.0/; summarized metadata only. '
                              'https://doi.org/10.1088/2515-7639/ae6620 ; https://arxiv.org/abs/2610.14891')
    with dest.open('x') as out:
        json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')
    print(report['overlap']['cohorts'], flush=True)


if __name__ == '__main__':
    main()
