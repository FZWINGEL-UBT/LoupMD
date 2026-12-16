#!/usr/bin/env python3
"""Offline OMat24 training variants for the joint K5 continuation experiments.

Use the 131072-frame prepare_omat24.py output, never a validation file. Example:

  python3 prepare_tail.py --omat24-128k DATA/omat24_128k --outdir FRESH \
      --raw-dir DATA/omat24/raw --raw-dir DATA/omat24_32k/raw --recipe robust

rare/high/trim change only frame weights and need no raw directory. aug/robust
replace one geometry per eligible parent at its original index. added.xyz lists
all new geometries for the split audit; train.xyz is the ONLY file to train on.
For those continuations use unchanged MatPES and resume the joint checkpoint.

contacts replays the separate capacity experiment from the same original split,
using all 93 TRAIN shards and the frozen same-parent assignment. For this
recipe only, added.tsv has a sixth column giving the donor shard, since a
sibling can come from another temperature. Use the matched MatPES contact set
and train from scratch. See docs/loup_f/PRETRAINING_LONG.md.

Barroso-Luque et al., OMat24, https://arxiv.org/abs/2410.12771 §§2.2, 2.4
(CC BY 4.0). 241018 rattled-subsample TRAIN only. Thresholds, weights and
same-parent selection are Loup-F choices, not the paper's training recipe.
"""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
import zlib

from ase.data import chemical_symbols
from ase.stress import voigt_6_to_full_3x3_stress
import lmdb
import numpy as np

import prepare_omat24 as omat


TRAIN_SHA = '5fcf667e5c0fc498fa4692ec82455e90a408786b025028d175e820605597dca4'
CONTACT_SHA = '263be7b3aa794c584593b6e114b47dd604f3667dfa564bf7d27f952a8250ad80'


def weights(rows, recipe):
    """Normalize frame multipliers to mean one; max force is an atom norm in eV/Å."""
    v = np.array([r['max_force_eV_A'] for r in rows])
    if recipe == 'trim':
        w = np.maximum(.05, 3 / np.maximum(v, 3))
    else:
        def keys(row):
            elements = row['elements']
            return combinations_with_replacement(elements, 2) if recipe == 'rare' else elements

        counts = Counter(k for row in rows for k in keys(row))
        support = np.array([min(counts[k] for k in keys(row)) for row in rows])
        if recipe == 'rare':
            w = np.clip((500 / (50 + support)) ** .35, .5, 2) * (8 / np.maximum(v, 8))
        else:
            w = np.clip((2000 / (500 + support)) ** .35, .7, 1.7)
            w *= np.clip(v / 5, .6, 2) * (18 / np.maximum(v, 18))
    return w / w.mean()


def training_shards(raw_dirs, *, full=False):
    # The 23 original screen shards or all 93 of the 128k recipe. TRAIN only.
    for (split, temp), shards in omat.SHARDS.items():
        if split != 'train':
            continue
        members = shards | omat.EXTRA_SHARDS[temp]
        if full:
            members.update(omat.LARGE_SHARDS[temp])
        for i, digest in enumerate(members.values(), 1):
            suffix = '' if i == 1 else f'-{i}'
            name = f'train-{temp}{suffix}.aselmdb'
            path = next((d / name for d in raw_dirs if (d / name).is_file()), None)
            if path is None or omat.sha256(path) != digest:
                raise ValueError(f'Missing or changed training shard: {name}')
            yield path


def serialize(row, cell, pos, force, stress):
    wrapped = (pos @ np.linalg.inv(cell) % 1) @ cell
    tensor = voigt_6_to_full_3x3_stress(stress)
    sid = row['data']['sid']
    header = (f'Lattice="{omat.numbers(cell.flat)}" Properties=species:S:1:pos:R:3:forces:R:3 '
              f'energy={row["energy"]!r} stress="{omat.numbers(tensor.flat)}" pbc="T T T" source=dft sid={sid}')
    atoms = ''.join(f'{chemical_symbols[a]} {omat.numbers(p)} {omat.numbers(f)}\n'
                    for a, p, f in zip(row['numbers'], wrapped, force, strict=True))
    return header, atoms


def contact_replacements(rows, raw_dirs):
    """Replay audited TRAIN keys without reranking any examples on the holdout."""
    ledger = Path(__file__).resolve().parents[2] / 'docs/loup_f/capacity_donors.csv'
    by_shard = defaultdict(list)
    with ledger.open() as f:
        for record in csv.DictReader(f):
            i = int(record['slot'])
            # New endpoint-selected sibling supersedes the earlier peak-only
            # sibling. Otherwise keep that sibling on its original shard.
            shard = record['contact_shard'] or rows[i]['shard']
            key = record['contact_key'] or record['robust_key']
            by_shard[shard].append((i, int(key)))

    changes = {}
    for path in training_shards(raw_dirs, full=True):
        with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
            for i, key in by_shard.pop(path.name, ()):
                row = json.loads(zlib.decompress(txn.get(str(key).encode())))
                ref, meta = rows[i], row['data']
                if (meta['parent_id'] != ref['parent_id'] or meta['task_type'] != 'Static'
                        or len(row['numbers']) != ref['nsites'] or row['pbc'] != [True] * 3):
                    raise ValueError(f'Wrong TRAIN sibling at {path.name}:{key}')
                peak = max(sum(x * x for x in v) for v in row['forces']) ** .5
                cell, pos, force, stress = (np.asarray(row[k], float) for k in ('cell', 'positions', 'forces', 'stress'))
                geom, dmin = omat.geometry(np.asarray(row['numbers']), pos, cell, abs(np.linalg.det(cell)))
                if not 8 <= peak <= 150 or dmin < .75:
                    raise ValueError(f'Invalid contact geometry at {path.name}:{key}')
                changes[i] = (peak, geom, meta['sid'], key, *serialize(row, cell, pos, force, stress), path.name)
    if by_shard or len(changes) != 56690:
        raise ValueError('Incomplete contact assignment')
    return changes


def replacement_candidates(path, originals):
    """Select the strongest eligible sibling per exact parent in this TRAIN shard."""
    with lmdb.open(str(path), readonly=True, lock=False, subdir=False) as env, env.begin() as txn:
        parents = {}
        for index, orig in originals:
            ref = json.loads(zlib.decompress(txn.get(str(orig['key']).encode())))
            meta = ref['data']
            if meta['sid'] != orig['sid'] or meta['parent_id'] != orig['parent_id']:
                raise ValueError(f'Original training row mismatch: {path.name}:{orig["key"]}')
            label = meta['parent_prototype_label']
            if label:
                parents[meta['parent_id']] = index, meta['sid'], label, sorted(ref['numbers'])

        best = {}
        for key, blob in txn.cursor():
            if not key.isdigit():
                continue
            row = json.loads(zlib.decompress(blob))
            meta = row['data']
            if meta['parent_id'] not in parents:
                continue
            index, sid, label, species = parents[meta['parent_id']]
            if (meta['sid'] == sid or meta['parent_prototype_label'] != label
                    or sorted(row['numbers']) != species):
                continue
            if meta['task_type'] != 'Static' or not meta['sid'].startswith(meta['parent_id'] + '_'):
                raise ValueError(f'Unexpected calculation: {path.name}:{key!r}')
            n = len(species)
            vmax = max(sum(x * x for x in f) for f in row['forces']) ** .5
            if not 8 <= vmax <= 150 or vmax <= best.get(index, (0,))[0]:
                continue
            if not -30 <= row['energy'] / n <= 5 or max(map(abs, row['stress'])) > 2:
                continue
            cell = np.asarray(row['cell'], float)
            if not 3 <= abs(np.linalg.det(cell)) / n <= 120 or row['pbc'] != [True] * 3:
                continue
            if np.linalg.norm(np.linalg.inv(cell), axis=0).max() <= 1:
                best[index] = vmax, key

        # An unsafe or duplicate winner leaves the original intact; no second draw.
        for index, (vmax, key) in best.items():
            row = json.loads(zlib.decompress(txn.get(key)))
            cell, pos, force, stress = (np.asarray(row[k], float) for k in ('cell', 'positions', 'forces', 'stress'))
            if not all(np.isfinite(a).all() for a in (cell, pos, force, stress)):
                raise ValueError(f'Nonfinite labels: {path.name}:{key!r}')
            z = np.asarray(row['numbers'])
            geom, dmin = omat.geometry(z, pos, cell, abs(np.linalg.det(cell)))
            if dmin < .75:
                continue
            yield index, (vmax, geom, row['data']['sid'], int(key), *serialize(row, cell, pos, force, stress))


def replacements(rows, raw_dirs):
    by_shard = defaultdict(list)
    for i, row in enumerate(rows):
        by_shard[row['shard']].append((i, row))
    candidates = {}
    for path in training_shards(raw_dirs):
        candidates.update(replacement_candidates(path, by_shard[path.name]))
    seen = {r['geom_sha256'] for r in rows}
    for i in sorted(candidates):
        geom = candidates[i][1]
        if geom in seen:
            del candidates[i]
        else:
            seen.add(geom)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--omat24-128k', type=Path, required=True)
    parser.add_argument('--recipe', choices=('rare', 'trim', 'high', 'aug', 'robust', 'contacts'), required=True)
    parser.add_argument('--raw-dir', type=Path, action='append', default=[])
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.omat24_128k, args.outdir
    if out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error('Write the training files outside the repository')
    source = root / 'train.xyz'
    if omat.sha256(source) != TRAIN_SHA:
        raise ValueError('Expected the original OMat24 131072 training split')
    train = json.loads((root / 'provenance.json').read_text())['splits']['train']
    rows = train['selected']
    if train['sha256'] != TRAIN_SHA or len(rows) != 131072:
        raise ValueError('Training provenance mismatch')
    add = args.recipe in ('aug', 'robust', 'contacts')
    raw_dirs = args.raw_dir + [root / 'raw']
    if args.recipe == 'contacts':
        changes = contact_replacements(rows, raw_dirs)
    elif add:
        changes = replacements(rows, raw_dirs)
        if len(changes) != 26090:
            raise ValueError(f'Expected 26090 same-parent replacements, got {len(changes)}')
    else:
        changes = {}
        multipliers = weights(rows, args.recipe)
    out.mkdir(parents=True, exist_ok=False)
    if add:
        with (out / 'added.xyz').open('w', newline='\n') as xyz, (out / 'added.tsv').open('w', newline='\n') as tsv:
            for i in sorted(changes):
                v, geom, sid, key, header, atoms, *shard = changes[i]
                xyz.write(f'{rows[i]["nsites"]}\n{header}\n{atoms}')
                print(i, v, geom, sid, key, *shard, sep='\t', file=tsv)
    target = out / 'train.xyz'
    with source.open() as src, target.open('w', newline='\n') as dst:
        for i, row in enumerate(rows):
            count, header = next(src), next(src).rstrip()
            if row['nsites'] != int(count) or not header.endswith(' sid=' + row['sid']):
                raise ValueError(f'Training provenance mismatch at row {i}')
            atoms = ''.join(next(src) for _ in range(int(count)))
            if i in changes:
                v, _, _, _, header, atoms, *_ = changes[i]
                # Limit influence of extreme sibling forces without deleting labels.
                if args.recipe in ('robust', 'contacts'):
                    header += f' weight={min(1., (35 / v) ** 1.5):.9g}'
            elif not add:
                header += f' weight={multipliers[i]:.9g}'
            dst.write(f'{count}{header}\n{atoms}')
    digest = omat.sha256(target)
    if args.recipe == 'contacts' and digest != CONTACT_SHA:
        target.unlink()
        raise ValueError('Replayed bytes differ from the qualified contact training split')
    print(target, digest, 'replaced', len(changes))


if __name__ == '__main__':
    main()
