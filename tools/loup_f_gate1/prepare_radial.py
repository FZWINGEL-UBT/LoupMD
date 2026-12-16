#!/usr/bin/env python3
"""Append 131,072 OMat24 TRAIN frames to the targeted joint split (CPU only).

  python prepare_radial.py --cache-root CACHE --million MILLION --targeted EXTRA --outdir FRESH

Use the Linux prepare_million.py stack and its trusted, complete MILLION (including
its tmp/ TRAIN census), and the EXTRA output of prepare_targeted.py. CACHE holds
pinned inputs and the same raw OMat24 LMDBs. Only concatenate FRESH/omat24.xyz
AFTER MILLION/omat24.xyz and EXTRA/omat24.xyz. No MatPES additions. Source:
Barroso-Luque et al., arXiv:2410.12771, 241018 rattled subsampled TRAIN, CC BY 4.0.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_million as baseline

TARGET = 131072


def order(rows):
    # Cover low forces first. Rank by the *maximum* force norm, not a
    # component average that can hide an isolated high-force site.
    rows.sort()
    parents, forms = set(), set()
    families, systems, support = Counter(), Counter(), scan.prior.copy()
    gentle, diverse = [], []
    for peak, parent, form, family, name, key, envs in rows:
        if parent in parents or form in forms:
            continue
        system = verify.chemistry(form)
        if len(gentle) < TARGET//2:
            gentle.append((name, key))
            parents.add(parent)
            forms.add(form)
            families[family] += 1
            systems[system] += 1
            support.update(envs)
        else:
            # Strongly prefer new or sparse coordination motifs in the
            # remaining half. Avoid mining large-force outliers for novelty.
            rare = min(support[e] for e in envs)
            diverse.append((peak > 10, rare >= 10, rare > 0, peak, family, system, parent, form, name, key))
    # Interleave chemical systems and prototype families in rounds. A new
    # family or system gets priority over another common sibling.
    rounds = []
    for hot, common, known, peak, family, system, parent, form, name, key in sorted(diverse):
        rank = (hot, common, known, systems[system], families[family], peak)
        rounds.append((rank, parent, form, name, key))
        systems[system] += 1
        families[family] += 1
    keys = gentle
    for _, parent, form, name, key in sorted(rounds):
        if parent not in parents and form not in forms:
            keys.append((name, key))
            parents.add(parent)
            forms.add(form)
    scan.audit.update(shortlist_distinct_formulas=len(keys),
                      selection='Minimum peak per shard/parent/composition; 65536 gentlest distinct formulas before guards, then sparse coordination, chemical system and prototype rounds. One new formula and new parent per frame.')
    return keys


def prepare_shard(item):
    name, keys = item
    with scan.lmdb.open(str(scan.raw/name), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        return [scan.prep.record(False, scan.read(txn.get(str(k).encode())), name, k, -1) for k in keys]


def select(keys):
    rows = []
    ids, seen = set(), set()
    rejected = Counter()
    # Fetch only the ranked tranche plus a small reserve. Apply all original
    # raw-and-serialized cell, label and geometry guards before publishing.
    with get_context('fork').Pool(scan.WORKERS) as pool:
        start = 0
        while len(rows) < TARGET:
            batch = keys[start:start+TARGET-len(rows)+2048]
            assert batch, 'insufficient qualifying TRAIN frames'
            start += len(batch)
            shards = defaultdict(list)
            for name, key in batch:
                shards[name].append(key)
            prepared = {}
            for (name, subset), results in zip(shards.items(), pool.imap(prepare_shard, shards.items()), strict=True):
                for key, row in zip(subset, results, strict=True):
                    prepared[name, key] = row
            for key in batch:
                row = prepared.pop(key)
                if isinstance(row, str):
                    rejected[row] += 1
                    continue
                if row[3] in ids or row[9] > 50 or not all(
                    keys.isdisjoint(row[-2]) for keys in (seen, scan.held, scan.prior_mic)
                ):
                    rejected['duplicate_or_force'] += 1
                    continue
                rows.append(row)
                ids.add(row[3])
                seen.update(row[-2])
                if len(rows) == TARGET:
                    break
    scan.audit['rejected_before_cutoff'] = rejected
    random.Random('loup-f-radial-v1').shuffle(rows)
    return rows


def release(rows, targeted, work, dest):
    out = work/'publish'
    out.mkdir()
    with (out/'omat24.xyz').open('wb') as xyz, (out/'omat24.csv').open('w', newline='') as fp:
        writer = csv.writer(fp, lineterminator='\n')
        writer.writerow('frame shard key uid parent reduced_formula family temperature_K sites peak_eVA min_A volume_A3_per_atom reciprocal_max raw_mic_sha256 frame_sha256'.split())
        for i, row in enumerate(rows):
            writer.writerow([i, *row[1:13], row[-2][0].hex(), hashlib.sha256(row[-1]).hexdigest()])
            xyz.write(row[-1])
    rows.clear()
    print('independently rejoining emitted XYZ to raw TRAIN labels', flush=True)
    verify.verify(out, targeted)
    audit = json.dumps(scan.audit, sort_keys=True, indent=2)+'\n'
    (out/'radial_data_audit.json').write_text(audit)
    for path in out.iterdir():
        path.chmod(0o444)
    out.rename(dest)
    print(audit, flush=True)


def build(root, old, targeted, work, dest):
    global scan, verify
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'),
                      TMPDIR=str(work), CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    os.chdir(old)
    sys.path.insert(0, str(baseline.RECIPE))
    import radial_scan as scan
    import radial_verify as verify

    lib = work/'env.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared',
                    Path(__file__).with_name('radial_coordination.cpp'), '-o', lib], check=True)
    scan.freeze(old, targeted, lib)
    release(select(order(scan.candidates())), targeted, work, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-root', 'million', 'targeted', 'outdir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Assertions must be enabled')
    dest = args.outdir.resolve()
    if dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Choose a fresh output directory outside the repository')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Unmap env.so before deleting work on NFS.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        worker = get_context('fork').Process(target=build, args=(args.cache_root.resolve(strict=True),
            args.million.resolve(strict=True), args.targeted.resolve(strict=True), Path(tmp), dest))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(worker.exitcode)


if __name__ == '__main__':
    main()
