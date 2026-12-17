#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Join terminal native VALID peak-SSE records to their frozen frame IDs. No exclusions."""

import argparse
import csv
from math import sqrt
from pathlib import Path
import re

from pretrain import BASE, HEADS, fields, load, require, sha256


def frames(cache):
    # The trainer concatenates VALID heads in command order and logs global zero-based indices.
    paths = list(BASE['validation'])
    rows, atoms, args = [], {}, []
    for head,name,key in zip(HEADS,paths,('matpes_id','sid'),strict=True):
        path = cache/name
        require(sha256(path)==BASE['validation'][name], 'Changed VALID input')
        args.append(f'{head}={path}')
        atoms[head] = 0
        with path.open() as f:
            for i in range(512):
                n = int(next(f))
                uid, = re.findall(rf'(?:^|\s){key}=([^\s]+)',next(f))
                rows.append((head,i,uid,n))
                atoms[head] += n
                for _ in range(n):
                    next(f)
            require(not f.read().strip(), 'Unexpected VALID count')
    return rows, atoms, args


def terminal(ledger):
    receipt = load(ledger)
    root = Path(receipt['root'])
    table = ledger.with_suffix('.csv')
    require(sha256(table)==receipt['table_sha256'], 'Changed epoch ledger')
    rows, totals, args = frames(root.parent)
    with table.open() as f:
        curves = {f"{r['arm']}-{r['seed']}":r for r in csv.DictReader(f)}
    require(curves.keys()==receipt['fits'].keys(), 'Wrong set of fits')
    for name,fit in receipt['fits'].items():
        row = curves[name]
        cmd = fit['command']
        epoch = cmd[cmd.index('--epochs')+1]
        require(row['epoch']==epoch and row['checkpoint_sha256']==fit['final'] and
                [cmd[i+1] for i,t in enumerate(cmd) if t=='--valid-head']==args, 'Wrong terminal fit or head order')
        log = root/'runs'/name/'train.log'
        require(sha256(log)==fit['log_sha256'], 'Changed native log')
        peaks = [p for p in fields(log.read_text(),'Influence') if p['epoch']==epoch]
        require([p['head'] for p in peaks]==list(HEADS), 'Incomplete terminal influence')
        for p in peaks:
            index = int(p['valid_index'])
            require(0<=index<len(rows), 'Unknown VALID index')
            head,local,uid,n = rows[index]
            share,force = float(p['head_SSE_share']),float(p['frame_F_meV_A'])
            require(head==p['head'] and n==int(p['atoms']) and 0<share<=1, 'Invalid VALID join')
            # Native SSE sums force components, not per-frame means. Check the printed 2-decimal head RMSE.
            rmse = row[f'{head}_F']
            require(abs(force*sqrt(n/(totals[head]*share))-float(rmse))<=.0050001,
                    f'Inconsistent force SSE for {name} {head}')
            yield dict(study=ledger.stem,arm=row['arm'],seed=row['seed'],epoch=epoch,head=head,
                       valid_index=index,head_index=local,uid=uid,atoms=n,frame_F_meV_A=force,
                       head_F_meV_A=rmse,head_SSE_share=share)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('ledger',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    rows = [r for ledger in args.ledger for r in terminal(ledger)]
    with args.out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
