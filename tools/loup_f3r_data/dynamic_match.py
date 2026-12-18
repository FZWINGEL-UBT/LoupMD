#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Measure possible TRAIN-only swaps, not an instruction to swap anything.

OMat24 (Barroso-Luque et al., https://arxiv.org/abs/2410.12771), CC BY 4.0.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

import dynamic as dyn
import dynamic_qa as qa
from scale_base import HOME, RELEASE, WORK, FIELDS, ADD3, ADD5, ORDINARY, digest, pinned, require, save
from scale_scan import DTYPE


def static_join(index, binary, tickets):
    """Reject every alias, even a collision with the row it could replace."""
    owners, identities, by_parent, sizes = {}, {}, {}, set()
    for r in tickets:
        p = r['parent']
        require(p not in by_parent, 'multiple candidate steps for one AGM')
        by_parent[p] = r
        sizes.add((r['reduced_formula'], r['sites']))
        for k, v in r.items():
            if k.endswith(('_mic_sha256', '_xyz_sha256', '_grid_sha256')):
                owners[bytes.fromhex(v)] = p
        identities[r['uid']] = identities[r['trajectory']] = p
    pairs = defaultdict(list)
    files, aliases = {}, set()
    checked = 0
    with ExitStack() as stack, index.open(newline='') as f:
        reader = csv.reader(f)
        require(next(reader) == FIELDS and len(binary) == ADD3 + ADD5, 'static source schema')
        count = 0
        for row in reader:
            if row[24] not in ('add3.xyz','add5.xyz'):
                continue
            slot = int(row[0]) - ORDINARY
            file = row[24]
            require(slot == count and file == ('add3.xyz' if slot < ADD3 else 'add5.xyz'), 'static order')
            count += 1
            uid, parent = row[3:5]
            require(uid not in identities and row[15] not in identities, 'static aliases dynamic UID/trajectory')
            if parent in by_parent:
                t = by_parent[parent]
                require(t['relation'] == 'repeat' and (row[5], row[7]) == (t['reduced_formula'], t['sites']),
                        'incompatible parent')
            if (row[5], row[7]) not in sizes:
                continue
            item = binary[slot]
            require(item['mic'].tobytes().hex() == row[13] and int(item['pid']) == int(parent[3:]) and
                    int(item['sites']) == int(row[7]) and item['uid'].tobytes() == hashlib.sha256(uid.encode()).digest()
                    and row[18] == '241018' and row[15] == uid and not row[16], 'draw/ledger identity')
            if file not in files:
                files[file] = stack.enter_context((RELEASE/file).open('rb'))
            keys = qa.serialized(files[file], row[19], row[20], row[14], uid, row[5])
            for k in (*keys, *(item[k].tobytes() for k in ('mic','xyz','grid'))):
                if k in owners:
                    aliases.add(owners[k])
            checked += 1
            if parent not in by_parent:
                continue
            ratio = float(by_parent[parent]['volume_A3_per_atom']) / float(row[10])
            pairs[parent].append((abs(ratio-1), slot, file[:-4], row[17], int(row[21]), int(row[22]), ratio))
    require(count == ADD3 + ADD5, 'incomplete static join')
    return pairs, aliases, checked


def summarize(out, tickets, pairs, aliases, block, tight):
    # G formula and size for a given approved parent are fixed. One dynamic
    # candidate per parent makes the closest eligible choices injective.
    rows = []
    counts, sources, composition, static = Counter(parents=0), Counter(), Counter(), Counter()
    for r in tickets:
        p = r['parent']
        if p in aliases or p not in pairs:
            continue
        options = [opt for opt in pairs[p] if (block == 'union' or opt[2] == block)]
        if not options:
            continue
        _, slot, add, temp, low, high, ratio = min(options)
        if tight and not .95 <= ratio <= 1.05:
            continue
        rows.append((r['frame'], ORDINARY+slot, add, ratio))
        counts.update(parents=1, possible_slots=sum(not tight or .95 <= x[-1] <= 1.05 for x in options),
                      atoms=int(r['sites']), dynamic_low=int(r['low_sites']), dynamic_high=int(r['high_sites']),
                      static_low=low, static_high=high, unknown_scf=int(r['scf'] == 'unknown'))
        sources[r['source']] += 1
        composition[r['edition']+'/'+r['source']] += 1
        static[temp] += 1
    suffix = '5pct' if tight else 'all'
    pin = dyn.write(out/f'{block}-{suffix}.csv', ['ticket','static_frame','file','dynamic_over_static_vpa'], rows)
    return dict(counts, sources=sources, editions=composition, static=static, sha256=pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qa_dir', type=Path)
    parser.add_argument('qa_sha256')
    parser.add_argument('draw_sha256')
    parser.add_argument('index_sha256')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    src, out = args.qa_dir.resolve(strict=True), args.out.resolve()
    require(src.parent == out.parent == HOME and not out.exists(), 'need fresh private output under NFS home')
    report = json.loads(pinned(src/'qa.json', args.qa_sha256).read_text())
    require(digest(Path(qa.__file__)) == report['script_sha256'] and
            digest(Path(dyn.__file__)) == report['metadata_script_sha256'], 'changed QA')
    dyn.setup(report['boundary_sha256'])
    pinned(Path('tmp/geometry.so'), report['geometry_sha256'])
    import geometry
    qa.geometry = geometry
    denied = qa.load_overlay(report['overlay_sha256'])
    with pinned(src/'tickets.csv', report['tickets_sha256']).open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == report['ticket_count'] and all(r['reduced_formula'] not in denied for r in rows), 'formula veto')
    draw = json.loads(pinned(WORK/'draw.json',args.draw_sha256).read_text())
    require(draw['overlay']['sha256'] == report['overlay_sha256'], 'incompatible static vetoes')
    selected = np.memmap(pinned(WORK/'selected.bin',draw['selected']), mode='r', dtype=DTYPE)
    index = pinned(RELEASE/'index.csv',args.index_sha256)
    pairs, aliases, checked = static_join(index, selected, rows)
    out.mkdir()
    by_block = {k:{'pm5' if tight else 'all':summarize(out,rows,pairs,aliases,k,tight) for tight in [False,True]}
                for k in ('add3','add5','union')}
    common = Counter()
    for p,opts in pairs.items():
        if p not in aliases:
            common['all'] += len({x[2] for x in opts}) == 2
            common['pm5'] += len({x[2] for x in opts if .95 <= x[-1] <= 1.05}) == 2
    for k in common:
        require(by_block['union'][k]['parents'] == by_block['add3'][k]['parents'] +
                by_block['add5'][k]['parents'] - common[k], 'noninjective match')
    alias_pin = dyn.write(out/'aliases.csv', ['parent'], ([p] for p in sorted(aliases)))
    final = dict(scope='OMat24 TRAIN only, private exclusion-only swap projections; no release or substitutions',
                 script_sha256=digest(Path(__file__)), qa_sha256=args.qa_sha256, index_sha256=args.index_sha256,
                 draw_sha256=args.draw_sha256, overlay_sha256=report['overlay_sha256'], matched=by_block,
                 common=common, serialized_checks=checked, aliases=len(aliases), aliases_sha256=alias_pin,
                 excluded_novel=sum(r['parent'] in aliases and r['relation']=='novel' for r in rows))
    save(out/'match.json',final)
    print(digest(out/'match.json'), 'match.json', {k:[v['all']['parents'],v['pm5']['parents']] for k,v in by_block.items()})


if __name__ == '__main__':
    main()
