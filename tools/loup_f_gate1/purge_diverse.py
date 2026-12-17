#!/usr/bin/env python3
"""Certify locked conditional stems against a smaller TRAIN set for FRESH fits.

  python purge_diverse.py --cache-root CACHE --data DATA --outdir FRESH
  mapfile -t args < FRESH/bp100/stratified.args
  # From CACHE, supply "${args[@]}" to loup_f_train, plus fresh model flags.

Inputs are the complete historical TRAIN ledgers and XYZ files, the diverse65
arms and *only* locked metadata (no evaluation labels). Cost caps of 10 and
100 basis points apply to the number of unique frames per arm before sampling.
Do not initialize, resume, or transfer from any unpurged model. Certification
is relative to this training pool only, not to all prior evaluation sets.

MatPES PBE (Kaplan et al., arXiv:2503.04070); OMat24 (Barroso-Luque et al.,
arXiv:2410.12771). AFLOW parent stem means the exact upstream label before
':'. MP provenance has no such annotation: conservatively remove *all* its
parents compatible with any chosen anonymous reduced stoichiometry.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import prepare_million as baseline

LOCK = '4d7bf040ff188fcbd15e5ab597a5bcece2a0d9fbd92dfa05091fafbe66ea8b84'
ARMS = ('random', 'stratified')
BUDGETS = (10, 100)


def metadata(data):
    path = data/'independent/locked'
    baseline.require_hash(path/'lock.json', LOCK)
    lock = json.loads((path/'lock.json').read_text())
    baseline.require_hash(path/'records.csv', lock['records_sha256'])
    with (path/'records.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    conditional = [r for r in rows if r['tier'] == 'conditional']
    assert len(conditional) == len({r['prototype_stem'] for r in conditional}) == 71
    for i, row in enumerate(conditional):
        assert int(row['frame']) == i
        assert hashlib.sha256((lock['seed']+row['uid']).encode()).hexdigest() == row['rank']
        assert hist.shape(row['reduced_formula']) == hist.stem_shape(row['prototype_stem'])
    return lock, conditional, {r['parent'] for r in rows}, {r['reduced_formula'] for r in rows}


def inputs(root, data, lock):
    pins = lock['history']
    arms = data/'diverse65'
    baseline.require_hash(arms/'diverse_audit.json', pins['diverse_audit_sha256'])
    extra = json.loads((arms/'diverse_audit.json').read_text())
    radial = json.loads(baseline.load('radial_data_audit.json', pins['radial_audit_sha256']))
    targeted = json.loads(baseline.load(radial['prefix_manifest'], radial['prefix_sha256']))
    blocks = {}

    def block(tag, folder, head, manifest, prefix):
        for ext in ('csv', 'xyz'):
            path = folder/f'{head}.{ext}'
            digest = manifest[f'{prefix}{ext}_sha256' if prefix else f'{head}.{ext}']
            baseline.require_hash(path, digest)
            blocks.setdefault(tag, {})[ext] = dict(path=str(path.relative_to(root)), sha256=digest)

    for head in ('matpes', 'omat24'):
        block(head+'_million', root/'loup-f-million/data', head, targeted[head], 'prefix_')
        block(head+'_targeted', root/'loup-f-tensor/data/extra', head, targeted[head], 'extra_')
    block('omat24_radial', root/'loup-f-radial-data/extra', 'omat24', radial['omat24'], 'extra_')
    for arm in ARMS:
        block(arm, arms/arm, 'omat24', extra[arm]['sha256'], '')
    return blocks


def census(root, blocks, groups, stems, held_parents, held_formulas):
    # Verify both arms, including the shared prefix once. No label fields
    # participate in the exclusion or the optimization. All pinned OMat rows
    # must have a consistent, complete upstream parent annotation.
    known = {}
    sizes, masks = Counter(), defaultdict(int)
    vocabulary = set()
    for tag, block in blocks.items():
        mat = tag.startswith('matpes_')
        n = 0
        with (root/block['csv']['path']).open() as fp:
            reader = csv.reader(fp)
            assert next(reader)[:7] == 'frame shard key uid parent reduced_formula family'.split()
            for row in reader:
                uid, pid, form, family = row[3:7]
                assert int(row[0]) == n and pid not in held_parents and form not in held_formulas
                n += 1
                shape = hist.shape(form)
                if mat:
                    # The pinned MatPES mp_id column includes both mp- and mvc- roots.
                    assert pid and not pid.startswith('agm')
                    sizes[pid] += 1
                    masks[pid] |= groups.get(shape, 0)
                else:
                    stem = family.split(':')[0]
                    assert uid.startswith(pid+'_') and pid.startswith('agm')
                    assert stem and stem not in stems and hist.stem_shape(stem) == shape
                    assert known.setdefault(pid, stem) == stem
                    if tag == 'omat24_million':
                        vocabulary.update(re.findall('[A-Z][a-z]?', form))
        block['frames'] = n
    assert len(vocabulary) == 83
    # A parent can touch several shapes. Charge its entire closure exactly
    # once whenever its mask intersects the proposed set of target shapes.
    costs = Counter()
    for pid, mask in masks.items():
        costs[mask] += sizes[pid]
    return masks, costs, vocabulary, len(known)


def optimize(groups, rows, costs, total):
    # Just ten anonymous shapes, so exhaust all 1,024 unions. Maximize the
    # number of locked stems, minimize dropped frames, break any remaining
    # tie by the precommitted SHA rank. No greedy benefit/cost heuristic.
    ranked = sorted((r['rank'], groups[hist.shape(r['reduced_formula'])]) for r in rows)
    choices = []
    for mask in range(1 << len(groups)):
        loss = sum(n for touched, n in costs.items() if mask & touched)
        ranks = tuple(rank for rank, bit in ranked if bit & mask)
        choices.append((-len(ranks), loss, ranks, mask))
    plans = {}
    for bp in BUDGETS:
        cap = total*bp//10000
        neg, loss, _, mask = min(c for c in choices if c[1] <= cap)
        plans[f'bp{bp}'] = dict(budget_bp=bp, cap_frames=cap, mask=mask, certified_stems=-neg,
                                drop_frames=loss, retained_frames=total-loss,
                                next_count_min_loss=min((c[1] for c in choices if c[0] < neg), default=None))
    return plans


def table(stack, path, columns):
    writer = csv.writer(stack.enter_context(path.open('w', newline='')), lineterminator='\n')
    writer.writerow(columns.split())
    return writer


def compact(root, blocks, plans, masks, groups, selected, vocabulary, out):
    # Single pass through both TRAIN XYZ blocks. Verify every frame against
    # the pinned ledger, and write survivors byte-for-byte in original order.
    # OMat24 is never copied: the checked original blocks are reused as-is.
    targets, kept, omitted = {}, defaultdict(set), defaultdict(set)
    with ExitStack() as stack:
        for name, plan in plans.items():
            folder = out/name
            folder.mkdir()
            records = table(stack, folder/'certified.csv', 'frame uid rank parent reduced_formula prototype_stem source')
            source_counts = Counter()
            for r in selected:
                if groups[hist.shape(r['reduced_formula'])] & plan['mask']:
                    records.writerow([r[k] for k in ('frame', 'uid', 'rank', 'parent', 'reduced_formula', 'prototype_stem', 'source')])
                    source_counts[r['source']] += 1
            assert sum(source_counts.values()) == plan['certified_stems']
            plan.update(certified_by_source=source_counts, dropped_by_block=Counter(), kept_by_block=Counter(),
                        removed_atoms=0, retained_atoms=0)
            stream = stack.enter_context((folder/'matpes.xyz').open('wb'))
            drops = table(stack, folder/'drop.csv', 'block frame global_frame uid parent reduced_formula anonymous_counts sites frame_sha256')
            targets[name] = (stream, drops, set(), hashlib.sha256())
        offset = 0
        for tag in ('matpes_million', 'matpes_targeted'):
            block = blocks[tag]
            frames = boundary.frames(root/block['xyz']['path'])
            with (root/block['csv']['path']).open() as fp:
                for r, (n, h, lines) in zip(csv.DictReader(fp), frames, strict=True):
                    raw = n+h+b''.join(lines)
                    pid, form = r['parent'], r['reduced_formula']
                    assert hashlib.sha256(raw).hexdigest() == r['frame_sha256']
                    assert boundary.identity(h) == (r['uid'], pid) and int(n) == int(r['sites'])
                    z = bytes(sorted(boundary.Z[a.split(None, 1)[0].decode()] for a in lines))
                    assert boundary.formula(z) == form
                    shape = hist.shape(form)
                    for name, plan in plans.items():
                        stream, drops, species, digest = targets[name]
                        if masks[pid] & plan['mask']:
                            omitted[name].add(pid)
                            plan['dropped_by_block'][tag] += 1
                            plan['removed_atoms'] += len(z)
                            drops.writerow([tag, r['frame'], offset+int(r['frame']), r['uid'], pid, form,
                                            ':'.join(map(str, shape)), len(z), r['frame_sha256']])
                        else:
                            assert not groups.get(shape, 0) & plan['mask']
                            kept[name].add(pid)
                            species.update(z)
                            plan['kept_by_block'][tag] += 1
                            plan['retained_atoms'] += len(z)
                            stream.write(raw)
                            digest.update(raw)
            offset += block['frames']
    for name, plan in plans.items():
        assert kept[name].isdisjoint(omitted[name]) and len(kept[name])+len(omitted[name]) == len(masks)
        assert sum(plan['dropped_by_block'].values()) == plan['drop_frames']
        assert sum(plan['kept_by_block'].values()) == offset-plan['drop_frames']
        _, _, species, digest = targets[name]
        assert {boundary.sym[z] for z in species} <= vocabulary
        baseline.require_hash(out/name/'matpes.xyz', digest.hexdigest())
        plan.update(dropped_parents=len(omitted[name]), retained_parents=len(kept[name]),
                    matpes_species=len(species), matpes_frames=offset-plan['drop_frames'])


def build(root, data, dest, out):
    lock, rows, parents, formulas = metadata(data)
    blocks = inputs(root, data, lock)
    shapes = Counter(hist.shape(r['reduced_formula']) for r in rows)
    groups = {shape: 1 << i for i, shape in enumerate(sorted(shapes))}
    masks, costs, vocabulary, omat_parents = census(root, blocks, groups,
        {r['prototype_stem'] for r in rows}, parents, formulas)
    common = ('omat24_million', 'omat24_targeted', 'omat24_radial')
    assert blocks['random']['frames'] == blocks['stratified']['frames'] == 65536
    total = sum(v['frames'] for k, v in blocks.items() if k != 'random')
    assert total == 1277952
    plans = optimize(groups, rows, costs, total)
    compact(root, blocks, plans, masks, groups, rows, vocabulary, out)
    with ExitStack() as stack:
        writer = table(stack, out/'shapes.csv', 'anonymous_counts locked_stems parent_closed_cost '+' '.join(plans))
        for shape, bit in groups.items():
            cost = sum(n for touched, n in costs.items() if touched & bit)
            writer.writerow([':'.join(map(str, shape)), shapes[shape], cost,
                             *(int(bool(p['mask'] & bit)) for p in plans.values())])
    for name, plan in plans.items():
        for arm in ARMS:
            args = ['--train-head', 'matpes='+os.path.relpath(dest/name/'matpes.xyz', root)]
            for tag in (*common, arm):
                args.extend(['--train-head', 'omat24='+blocks[tag]['xyz']['path']])
            tail = sum(blocks[tag]['frames'] for tag in (*common[1:], arm))
            args.extend(['--epoch-samples', '1048576', '--balance-low', 'matpes=32768', '--protect-tail', f'omat24={tail}'])
            (out/name/f'{arm}.args').write_text('\n'.join(args)+'\n')
    audit = dict(lock_sha256=LOCK, records_sha256=lock['records_sha256'], inputs=blocks,
                 baseline_frames_per_arm=total, annotated_omat_parents_union=omat_parents,
                 original_matpes_parents=len(masks), vocabulary=sorted(vocabulary), plans=plans,
                 searched_unions=1 << len(groups),
                 objective='Maximize unique conditional stems, then minimize parent-closed frame loss, then locked SHA rank.',
                 scope='Fresh fits only. No unpurged initialization, transfer or resume. Exact OMat24 parent stem; MP anonymous stoichiometry veto. No global historical-evaluation novelty claim.',
                 outputs={str(p.relative_to(out)): census_module.sha(p) for p in out.rglob('*') if p.is_file()})
    (out/'manifest.json').write_text(json.dumps(audit, sort_keys=True, indent=2)+'\n')
    print(json.dumps(plans, sort_keys=True, indent=2))
    print('manifest.json SHA256', census_module.sha(out/'manifest.json'))


def main():
    global hist, boundary, census_module
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('cache-root', 'data', 'outdir'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    root, data = args.cache_root.resolve(strict=True), args.data.resolve(strict=True)
    dest = args.outdir.resolve()
    if not __debug__ or dest.exists() or dest.is_relative_to(baseline.RECIPE.parents[2]):
        parser.error('Enable assertions and choose a fresh directory outside the repository')
    os.environ.update(LOUPF_DATA_ROOT=str(root), LOUPF_TRAIN_LMDB=str(root/'loup-f-balance/data/raw'), CUDA_VISIBLE_DEVICES='')
    os.chdir(root/'loup-f-million/data')
    sys.path.insert(0, str(baseline.RECIPE))
    import boundary
    import census as census_module
    import holdout_history as hist

    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/'publish'
        out.mkdir()
        build(root, data, dest, out)
        for path in out.rglob('*'):
            if path.is_file():
                path.chmod(0o444)
        out.rename(dest)


if __name__ == '__main__':
    main()
