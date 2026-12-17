#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""CPU ledger for full-pool training. External development scores and physics are separate."""

import argparse
import csv
from pathlib import Path

import sys

import pretrain as train
from screen import FREEZE, HEADS, save, sha256

sys.path.insert(0,str(FREEZE.parent))
import freeze

require = train.require


def history():
    name = 'cross117_curves.csv'
    freeze.check_files(freeze.DOC, {name:train.BASE['docs_sha256'][name]})
    records = {}
    for r in freeze.rows(name):
        if r['arm'] == train.BASE['arm']:
            records[int(r['seed']),int(r['epoch'])] = r
    require(len(records) == 36,'Incomplete E12 reference')
    return records


def flattened(valid):
    return {f'{head}_{metric}':valid[head][metric] for head in HEADS for metric in 'EFS'}


def audit(root, data, refs, host, arm, epochs=24):
    sm, seed, _ = train.stations(epochs)[host]
    folder = root/'runs'/f'{arm}-{seed}'
    plan, fit, cmd = [train.load(folder/f'{name}.json') for name in ('plan','fit','command')]
    require((plan['host'],plan['sm'],plan['seed'],plan['arm']) == (host,sm,seed,arm) and
            (plan['md'],plan['source']) == (train.PIN,train.SOURCE) and
            (plan['runner'] == sha256(Path(train.__file__)) or
             (epochs == 24 and plan['runner'] == train.E24_RUNNER)) and
            plan['frozen'] == sha256(root/'frozen.json'),
            'Different host, source, runner or TRAIN recipe')
    trainer = Path(cmd[0])
    require(cmd == train.recipe(root.parent,trainer,arm,seed,data,epochs) and
            all(sha256(trainer.parent/name) == digest for name,digest in plan['binaries'].items()),
            'Changed command or native binaries')
    names = {f'epoch-{i}.loupf' for i in range(epochs+1)}
    names.update(('final.loupf','plan.json','command.json','train.log','train.stderr'))
    files = fit['files']
    require(set(files) == names and all(sha256(folder/name) == files[name] for name in names),
            f'Changed fit artifact in {folder}')
    require(files[f'epoch-{epochs}.loupf'] == files['final.loupf'] == fit['final'], 'Terminal bytes differ')
    fit_data = train.metrics(folder,arm,epochs)
    if epochs == 100:
        old, table = train.reference()
        previous = old[folder.name]
        train.match_recipe(previous,cmd,plan['binaries'])
        require(previous['init'] == fit_data['init'], 'Different E24 initialization')
        with table.open() as f:
            history24 = [r for r in csv.DictReader(f) if r['arm']==arm and int(r['seed'])==seed]
        require(len(history24)==24 and all(str(row[k]) == prior[k] for row,prior in
                zip(fit_data['curve'][:24],history24,strict=True) for k in (*train.WORK,'draw')),
                f'Wrong E24 exposure: {folder}')
    rows = []
    for row in fit_data['curve']:
        i = row['epoch']
        if i <= 12:
            old = refs[seed,i]
            require(all(str(row[k]) == old[k] for k in (*train.WORK,'draw')),
                    f'Wrong historical exposure: {folder} epoch {i}')
        require(row['train_s'] <= fit['wall_s'], 'Train exceeds wall')
        rows.append(dict(arm=arm,seed=seed,host=host,**{k:v for k,v in row.items() if k != 'valid'},
                         **flattened(row['valid']),checkpoint_sha256=files[f'epoch-{i}.loupf']))
    receipt = dict(plan=plan,command=cmd,wall_s=fit['wall_s'],fit_sha256=sha256(folder/'fit.json'),
                   log_sha256=files['train.log'],final=fit['final'],initial=files['epoch-0.loupf'],
                   initial_valid=fit_data['initial_valid'],init=fit_data['init'],terminal=fit_data['terminal'])
    return fit_data,receipt,rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--epochs',type=int,choices=train.HORIZONS,default=24)
    args = cli.parse_args()
    epochs = args.epochs
    root = args.root.resolve()
    data = freeze.arguments(root.parent,False)
    require(data == train.load(root/'frozen.json'), 'Frozen input changed')
    refs = history()
    records, fits, rows, reached = {}, {}, [], {}
    for host,(_,seed,order) in train.stations(epochs).items():
        for arm in order:
            record, receipt, table = audit(root,data,refs,host,arm,epochs)
            records[arm,seed] = record
            fits[f'{arm}-{seed}'] = receipt
            rows.extend(table)
            print(arm,seed,table[-1]['train_s'],receipt['wall_s'],receipt['final'],record['curve'][-1]['valid'])
        if len(order) == 1:
            continue
        b0, p = (records[a,seed] for a in ('B0','P'))
        train.compare(b0,p)
        plans = [fits[f'{a}-{seed}']['plan'] for a in ('B0','P')]
        require(all(plans[0][k] == plans[1][k] for k in ('gpu','binaries')), 'Different paired devices or builds')
        budget = b0['curve'][-1]['train_s']
        terminal = p['curve'][-1]['train_s']
        attained = max((r['epoch'] for r in p['curve'] if r['train_s'] <= budget),default=None)
        reached[seed] = dict(B0_train_s=budget,P_train_s=terminal,ratio=terminal/budget,
                             seconds_minus_budget=terminal-budget,last_P_epoch_within_budget=attained)
    primary = 'Terminal EMA, B0 and P for each of seeds 42/43/44.'
    if epochs == 24:
        train.compare(records['B0',42],records['B0-repeat',42])
        require(fits['B0-42']['plan']['binaries'] == fits['B0-repeat-42']['plan']['binaries'], 'Different repeat executable')
        primary += ' B0-repeat-42 is auxiliary only.'
    args.out.mkdir(parents=True,exist_ok=True)
    table = args.out/f'pretrain_e{epochs}.csv'
    with table.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    inputs = {b['xyz']['path']:b['xyz']['sha256'] for b in freeze.training_blocks()}
    result = dict(scope=f'E{epochs} paired training only; VALID 512 frames per head is not external DEV.',
                  primary=primary,
                  units='E meV/atom, F meV/A, S meV/A^3. Times cumulative native training seconds; wall includes validation and saves.',
                  root=str(root),train=inputs,valid=train.BASE['validation'],archive_command=train.pilot_b0.COMMAND,
                  history_sha256=train.BASE['docs_sha256']['cross117_curves.csv'],
                  table_sha256=sha256(table),fits=fits,reached=reached)
    if epochs == 100:
        result['e24_receipt_sha256'] = train.E24_RECEIPT
    save(table.with_suffix('.json'),result)
    print(reached)


if __name__ == '__main__':
    main()
