#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU-only FACTO-S reconstruction on the signed nested C/P panels."""

import argparse
import json
from pathlib import Path

import medium_score as study
from scale_base import HOME, digest, pinned, require, save

MEDIUM = 'eaafa5618866956eda23caa0d23969793a87f080ab606fb74a9167a8ba928114'
SCORES = '309dd5a8b1f68147b8faf78fd0a21f70b4c0ab7613607599a5dc7dbebe246f08'
CONTROLS = '6311721a917453f4780316a17b5345d55ef28a00039281142793923fa26074dc'


def controls():
    panel = study.load(study.FACTO/'controls.json',CONTROLS)
    require(panel['medium']==MEDIUM and panel['controls']==study.CONTROL,'Different nested anchors')
    # F links its order file only at preparation; both original sources
    # must already have the exact bytes frozen by the F controls ledger.
    for root in (study.ORIGINAL,study.MEDIUM):
        pinned(root/'orders.json',panel['orders'])
    return pinned(HOME/'loup-f3r-mature/development/medium-v1/medium_score.json',SCORES)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    sub.add_parser('controls')
    for stage in ('score','verify'):
        command = sub.add_parser(stage)
        command.add_argument('training',help='Approved results/facto.json SHA256')
        command.add_argument('out',type=Path)
    args = cli.parse_args()
    old = controls()
    if args.stage=='controls':
        data = study.score(MEDIUM)
        require(old.read_bytes()==(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),
                'Historical B/S/M scores did not reproduce byte-for-byte')
        print('Reproduced',SCORES)
        return
    pinned(study.FACTO/'orders.json',study.load(study.FACTO/'controls.json',CONTROLS)['orders'])
    result = study.score(MEDIUM,facto=args.training)
    result['medium_scores'] = SCORES
    result['controls_sha256'] = CONTROLS
    ledger = study.load(study.FACTO/'results/facto.json',args.training)
    require(set(ledger['resources'])==set(ledger['fits']),'Missing measured F costs')
    for key,cost in ledger['resources'].items():
        clock = result['clocks'][key]
        require(0<clock['terminal_s']==cost['train_s']<=cost['wall_s'] and cost['peak_kib']>0,
                'Invalid or inconsistent train / wall seconds or peak RSS')
        clock.update(wall_s=cost['wall_s'],peak_kib=cost['peak_kib'])
    if args.stage=='score':
        require(not args.out.exists(),'Use a new receipt')
        save(args.out,result)
    else:
        require(json.loads(args.out.read_text())==json.loads(json.dumps(result,allow_nan=False)),
                'Changed nested F score')
    print(digest(args.out))


if __name__=='__main__':
    main()
