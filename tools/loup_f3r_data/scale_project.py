#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Project non-G identities separately. No coordinates, labels, or admissions."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from scale_base import HOME, WORK, digest, pinned, require, save
from scale_scan import SCAN
from scale_draw import overlay
import scale_boundary


def main():
    inventory = json.loads((SCAN/'inventory.json').read_text())
    sha = inventory['config']['boundary']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('overlay_sha256')
    args = parser.parse_args()
    policy = scale_boundary.prospective(HOME,sha)
    denied = overlay(sha,args.overlay_sha256)
    reasons, sites = Counter(), Counter()
    parents, forms = set(), set()
    tickets = WORK/'prospective.csv'
    with tickets.open('w') as out:
        out.write('member_index,key,uid,reduced_formula,sites,stem,tag\n')
        for j,pin in enumerate(inventory['receipts']):
            path = SCAN/f'{j:04d}.json'
            packet = json.loads(pinned(path,pin).read_text())
            with pinned(path.with_suffix('.csv'),packet['metadata_sha256']).open() as f:
                for ordinal,key,uid,form,n,stem,tag in csv.reader(f):
                    require(int(ordinal) == j, 'member ordinal')
                    parent = uid.partition('_')[0]
                    reason = policy.reason(uid,parent,form,int(n),stem,tag,uid)
                    if reason == 'novel' and form in denied:
                        reason = 'deny/added_formula'
                    reasons[reason] += 1
                    if reason == 'novel':
                        parents.add(parent)
                        forms.add(form)
                        sites[n] += 1
                        out.write(f'{j},{key},{uid},{form},{n},{stem},{tag}\n')
    require(sum(reasons.values()) == inventory['counts']['metadata_only'] and not reasons['repeat'], 'partition')
    receipt = dict(scope='Non-G static identities only, no label, geometry or admission checks',
                   inventory=digest(SCAN/'inventory.json'),boundary_sha256=sha,script=digest(Path(__file__)),
                   overlay_sha256=args.overlay_sha256,
                   tickets_sha256=digest(tickets),outcomes=reasons,sites=sites,parents=len(parents),formulas=len(forms))
    save(WORK/'prospective.json',receipt)
    print(receipt,flush=True)


if __name__ == '__main__':
    main()
